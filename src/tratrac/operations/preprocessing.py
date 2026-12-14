"""The pre-pass that resolves every geometric transform (``tratrac-preprocess``).

Two operations, one file, one owner: ``tratrac`` and ``tratrac-postprocess`` never estimate
ego-motion, resolve GSD scale, or fit a world-projection homography themselves -- they only
ever read rows this module writes. See "Detector-free ego-motion" in
infrastructure/video/ego_motion_orb.py's module docstring.

``estimate_transforms`` (mandatory before every ``tratrac`` run, even a static camera):
walks the video once with masked ORB + RANSAC (only if ``background_zones`` is given --
otherwise there is no ego-motion to estimate), resolves the GSD scale from drone geometry
or a direct value, and writes both as rows -- one ego-motion row and one scale row per
frame -- plus the keyframe-anchor PNGs an operator draws exclusion-zone/calibration
correspondences on. No detector, no tracker, no track record.

``fit_projection`` (run after an operator authors ``calibration.json`` against
``estimate_transforms``' anchor PNGs): fits a world-projection homography and writes it to
the same transforms file, materialized as one row per frame already in the file. Never
touches the video -- a fast file-in/file-out step, so re-fitting a different calibration
costs one quick call, not a re-walk.
"""

from __future__ import annotations

import bisect
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from tratrac.application.progress import NullProgressReporter
from tratrac.application.road_graph import plane_id_for_point, to_global_plane_polygons
from tratrac.calibration.drone_specs import known_models, lookup
from tratrac.calibration.gsd import ground_sample_distance
from tratrac.calibration.srt_parser import mean_altitude
from tratrac.domain.geometry import Point2D, Transform2D
from tratrac.domain.ports import (
	AnchorSink,
	CoordinateTransform,
	EgoMotionEstimator,
	ProgressReporter,
)
from tratrac.domain.progress import StageAdvanced, StageFinished, StageStarted
from tratrac.domain.world import Calibration, Correspondence
from tratrac.infrastructure.anchors.recording import AnchorRecordingEgoMotionEstimator
from tratrac.infrastructure.anchors.sink import AnchorImageSink
from tratrac.infrastructure.background.json import load_background_zones
from tratrac.infrastructure.road_graph.json import load_plane_zones
from tratrac.infrastructure.transform.recording import RecordingEgoMotionEstimator
from tratrac.infrastructure.transform.records import (
	HomographyFunction,
	ScaleFunction,
	TransformRow,
	publish,
	read_jsonl,
	staging_path,
	write_jsonl,
)
from tratrac.infrastructure.transform.sink import (
	CANVAS_PAD,
	CoordinateTransformSink,
	read_ego_motion,
	whole_canvas,
)
from tratrac.infrastructure.video.ego_motion_orb import (
	BackgroundZoneMaskSource,
	OrbEgoMotionEstimator,
)
from tratrac.infrastructure.video.opencv import OpenCvVideoSource
from tratrac.infrastructure.world.calibration import compute_homography, load_calibration
from tratrac.operations.errors import OperationError, OutputExistsError


@dataclass(frozen=True, slots=True)
class EstimateRequest:
	"""Inputs for ``estimate_transforms``.

	The scale is a one-of: ``meters_per_pixel`` directly, or ``drone_model`` plus an
	altitude source (``altitude_m`` or an ``srt`` sidecar). The ORB knobs only matter
	when ``background_zones`` is given.
	"""

	video: Path
	out: Path
	background_zones: Path | None = None
	anchors_dir: Path | None = None
	meters_per_pixel: float | None = None
	drone_model: str | None = None
	altitude_m: float | None = None
	srt: Path | None = None
	n_features: int = 2000
	match_ratio: float = 0.75
	min_matches: int = 10
	ransac_threshold: float = 3.0
	min_anchor_overlap: float = 0.6
	overwrite: bool = False


@dataclass(frozen=True, slots=True)
class EstimateResult:
	frames: int
	scale: float  # metres per pixel
	out: Path
	anchors_dir: Path | None


@dataclass(frozen=True, slots=True)
class ProjectRequest:
	"""Inputs for ``fit_projection``: fits against ``transforms`` (an estimate run's
	output) from the operator-authored ``calibration``; ``plane_zones`` selects one
	homography per elevation plane instead of one per anchor."""

	transforms: Path
	calibration: Path
	plane_zones: Path | None = None


@dataclass(frozen=True, slots=True)
class ProjectResult:
	frames: int
	transforms: Path


def estimate_transforms(
	request: EstimateRequest, *, reporter: ProgressReporter | None = None
) -> EstimateResult:
	"""Walk the video once and write its ego-motion + scale rows (+ anchor PNGs).

	Raises ``OperationError`` for an invalid request or unreadable input, and
	``OutputExistsError`` for an existing ``out`` without ``overwrite``.
	"""
	reporter = reporter or NullProgressReporter()
	out, anchors_dir = request.out, request.anchors_dir
	if out.exists() and not request.overwrite:
		raise OutputExistsError(out)
	if anchors_dir is not None and anchors_dir.exists() and anchors_dir.is_file():
		raise OperationError(f"{anchors_dir} must be a directory, not a file.")
	zones = None
	if request.background_zones is not None:
		try:
			zones = load_background_zones(request.background_zones)
		except (ValueError, OSError) as exc:
			raise OperationError(str(exc)) from exc

	out.parent.mkdir(parents=True, exist_ok=True)
	try:
		source = OpenCvVideoSource(request.video)
	except ValueError as exc:
		raise OperationError(str(exc)) from exc

	with source:
		width, height = source.metadata.width, source.metadata.height
		try:
			scale = resolve_scale(
				meters_per_pixel=request.meters_per_pixel,
				drone_model=request.drone_model,
				altitude_m=request.altitude_m,
				srt=request.srt,
				image_width_pixels=width,
			)
		except ValueError as exc:
			raise OperationError(str(exc)) from exc

		with (
			CoordinateTransformSink(out, width=width, height=height) as sink,
			anchor_sink(anchors_dir, wanted=zones is not None) as anchors,
		):
			estimator: EgoMotionEstimator | None = None
			if zones is not None:
				anchor_poses: list[Transform2D] = []
				orb = OrbEgoMotionEstimator(
					n_features=request.n_features,
					match_ratio=request.match_ratio,
					min_matches=request.min_matches,
					ransac_threshold=request.ransac_threshold,
					min_anchor_overlap=request.min_anchor_overlap,
					mask_source=BackgroundZoneMaskSource(zones),
					anchor_observer=(
						(lambda _index, pose: anchor_poses.append(pose))
						if anchors is not None
						else None
					),
				)
				estimator = RecordingEgoMotionEstimator(orb, sink)
				if anchors is not None:
					estimator = AnchorRecordingEgoMotionEstimator(estimator, anchor_poses, anchors)
			total = source.metadata.total_frames if source.metadata.total_frames > 0 else None
			n_frames = 0
			zone = whole_canvas(width, height)
			reporter.receive(StageStarted("Estimating", total=total, unit="frame"))
			for frame in source.frames():
				if estimator is not None:
					estimator.estimate(frame)
				sink.record_row(TransformRow(frame.index, zone, ScaleFunction(scale)))
				n_frames += 1
				reporter.receive(StageAdvanced("Estimating"))
			reporter.receive(StageFinished("Estimating"))

	return EstimateResult(frames=n_frames, scale=scale, out=out, anchors_dir=anchors_dir)


def fit_projection(request: ProjectRequest) -> ProjectResult:
	"""Fit a world-projection homography and write it into ``request.transforms``.

	Replaces any existing homography (and scale) rows, so re-running with a tweaked
	calibration is idempotent. Raises ``OperationError`` for an unreadable/invalid input or
	a calibration that cannot be fitted.
	"""
	transforms = request.transforms
	try:
		calibration_data = load_calibration(request.calibration)
	except (ValueError, OSError) as exc:
		raise OperationError(str(exc)) from exc
	try:
		pose = read_ego_motion(transforms)
		existing = read_jsonl(transforms)
	except (ValueError, OSError) as exc:
		raise OperationError(str(exc)) from exc
	if not existing:
		raise OperationError(f"{transforms} has no rows to fit against.")
	frame_indices = sorted({row.frame_index for row in existing})
	width, height = infer_canvas(existing[0].zone)

	try:
		if request.plane_zones is not None:
			rows = fit_per_plane(calibration_data, pose, request.plane_zones, frame_indices)
		else:
			rows = fit_whole_scene(calibration_data, pose, frame_indices, width, height)
	except ValueError as exc:
		raise OperationError(str(exc)) from exc

	# Replace, not append: re-running project (e.g. with a tweaked calibration.json)
	# must stay idempotent -- appending would leave the old homography rows in place
	# too, and TransformTable would then see two rows per (frame, zone) and raise
	# "ambiguous" on every read. Scale rows are dropped too, not just homography ones:
	# once a homography is fitted it supersedes the GSD scale for that zone (postprocess
	# uses ScaleFunction(1.0) whenever homography rows are present), and a scale row shares
	# the whole-canvas zone with a whole-scene homography row, so leaving it in place would
	# make every frame ambiguous for exactly the same reason.
	kept = [
		row for row in existing if not isinstance(row.function, HomographyFunction | ScaleFunction)
	]
	staging = staging_path(transforms)
	write_jsonl(staging, [*kept, *rows])
	publish(staging, transforms)
	return ProjectResult(frames=len(frame_indices), transforms=transforms)


def resolve_scale(
	*,
	meters_per_pixel: float | None,
	drone_model: str | None,
	altitude_m: float | None,
	srt: Path | None,
	image_width_pixels: int,
) -> float:
	"""Mirrors the old ``[calibration]`` one-of: a direct value, or a drone model plus
	an altitude source. Raises ``ValueError`` on an invalid/incomplete combination."""
	if meters_per_pixel is not None and drone_model:
		raise ValueError("specify exactly one of `meters_per_pixel` or `drone_model`, not both.")
	if meters_per_pixel is not None:
		if meters_per_pixel <= 0.0:
			raise ValueError("`meters_per_pixel` must be positive.")
		return meters_per_pixel
	if drone_model:
		if drone_model.lower() not in known_models():
			known = ", ".join(known_models())
			raise ValueError(f"`drone_model` {drone_model!r} is unknown; known: {known}.")
		spec = lookup(drone_model)
		if altitude_m is not None:
			if altitude_m <= 0.0:
				raise ValueError("`altitude_m` must be positive.")
			altitude = altitude_m
		elif srt is not None:
			altitude = mean_altitude(srt)
		else:
			raise ValueError("`drone_model` needs `altitude_m` (> 0) or `srt`.")
		return ground_sample_distance(
			sensor_width_mm=spec.sensor_width_mm,
			focal_length_mm=spec.focal_length_mm,
			altitude_m=altitude,
			image_width_pixels=image_width_pixels,
		)
	raise ValueError("set `meters_per_pixel`, or `drone_model` with `altitude_m` or `srt`.")


@contextmanager
def anchor_sink(out_dir: Path | None, *, wanted: bool) -> Iterator[AnchorSink | None]:
	if out_dir is None or not wanted:
		yield None
		return
	with AnchorImageSink(out_dir) as sink:
		yield sink


def infer_canvas(sample_zone: tuple[Point2D, ...]) -> tuple[int, int]:
	"""Recover the frame's (width, height) from a whole-canvas zone already in the
	file -- ``estimate`` always writes at least one (its scale rows), so ``project``
	never needs to reopen the video to know the canvas size. ``whole_canvas`` pads
	every side by ``CANVAS_PAD``, so that's subtracted back out here."""
	width = round(max(p.x for p in sample_zone) - CANVAS_PAD)
	height = round(max(p.y for p in sample_zone) - CANVAS_PAD)
	return width, height


def fit_whole_scene(
	calibration: Calibration,
	pose: CoordinateTransform,
	frame_indices: list[int],
	width: int,
	height: int,
) -> list[TransformRow]:
	"""Group correspondences by anchor ``reference_frame``, fit one homography per
	anchor, then materialize a row for every frame in ``frame_indices`` -- the
	nearest-anchor assignment is resolved here, once, not left for a reader."""
	by_anchor: dict[int, list[Correspondence]] = defaultdict(list)
	for correspondence in calibration.correspondences:
		by_anchor[correspondence.reference_frame].append(correspondence)
	homography_by_anchor = {
		anchor: _fit_homography(group, pose) for anchor, group in by_anchor.items()
	}
	anchor_frames = sorted(homography_by_anchor)
	zone = whole_canvas(width, height)
	return [
		TransformRow(
			frame_index,
			zone,
			_homography_function(homography_by_anchor[_nearest(anchor_frames, frame_index)]),
		)
		for frame_index in frame_indices
	]


def fit_per_plane(
	calibration: Calibration,
	pose: CoordinateTransform,
	plane_zones_path: Path,
	frame_indices: list[int],
) -> list[TransformRow]:
	"""Group correspondences by which plane zone they classify into, fit one
	homography per plane, materialize a row for every frame per plane -- the row's
	``zone`` is that plane's own global polygon, so no reader ever needs
	``plane_zones.json`` again."""
	plane_zones = load_plane_zones(plane_zones_path)
	global_planes = to_global_plane_polygons(plane_zones, pose)
	zone_by_plane = dict(global_planes)

	by_plane: dict[int, list[Correspondence]] = defaultdict(list)
	for correspondence in calibration.correspondences:
		point = pose.apply(correspondence.image, correspondence.reference_frame)
		by_plane[plane_id_for_point(point, global_planes)].append(correspondence)

	rows: list[TransformRow] = []
	for plane_id, group in by_plane.items():
		zone = zone_by_plane.get(plane_id)
		if zone is None:
			raise ValueError(
				f"correspondence(s) classified into plane {plane_id}, which has no drawn "
				f"zone in {plane_zones_path}; every correspondence must fall inside an "
				"explicitly-drawn plane zone."
			)
		function = _homography_function(_fit_homography(group, pose))
		rows.extend(TransformRow(frame_index, zone, function) for frame_index in frame_indices)
	return rows


def _fit_homography(group: list[Correspondence], pose: CoordinateTransform) -> NDArray[np.float64]:
	image_points = [pose.apply(c.image, c.reference_frame) for c in group]
	world_points = [c.world for c in group]
	return compute_homography(image_points, world_points)


def _homography_function(matrix: NDArray[np.float64]) -> HomographyFunction:
	return HomographyFunction(tuple(float(v) for v in matrix.flatten()))


def _nearest(sorted_frames: list[int], frame_index: int) -> int:
	"""The entry in ``sorted_frames`` closest to ``frame_index`` (same "nearest
	keyframe" rule the ORB stabilizer itself uses to decide when an anchor is
	still representative)."""
	i = bisect.bisect_left(sorted_frames, frame_index)
	if i == 0:
		return sorted_frames[0]
	if i == len(sorted_frames):
		return sorted_frames[-1]
	before, after = sorted_frames[i - 1], sorted_frames[i]
	return before if frame_index - before <= after - frame_index else after
