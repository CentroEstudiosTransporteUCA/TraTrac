"""The trajectory renderer (``tratrac-render``): draw a `.trj` over its source clip.

Post-hoc visualization: draws an SSAM ``.trj``'s bumpers/IDs/trails over its source
clip and writes an overlay video. This is the rendering that used to run *inside*
the live pipeline (``export.video_out``) and in ``tratrac-smooth --video-out`` —
pulled out into its own operation so a run only detects/tracks/exports and never pays the
per-frame video-encode cost (see infrastructure/export/overlay_video.py's module docstring).

It reuses the pipeline's ``OverlayVideoExporter`` drawing engine; the only thing
that changes from the old in-pipeline path is the *source* of the vehicle states:
``read_trj`` instead of live tracking. Frames are aligned by ``round(timestamp * fps)``
(fps from the video, since the ``.trj`` carries time but not fps).

With ``--violations`` it also marks each non-compliant instance from a ``validate_trj.py``
violations CSV (in red, in the same pass) — so one render gives "frame + trajectories +
violations" without a second encode.

For an ego-motion run the ``.trj`` (and violation) positions are in the global
stabilization frame; pass ``--transforms`` (the ``tratrac-preprocess estimate``
run's ``--out`` transforms file that produced ``input.transforms_in``) so each
frame's inverse transform maps everything back onto the raw video.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from tratrac.application.progress import NullProgressReporter
from tratrac.domain.geometry import Point2D, Transform2D
from tratrac.domain.ports import ProgressReporter
from tratrac.domain.progress import StageAdvanced, StageFinished, StageStarted
from tratrac.domain.vehicle import VehicleState
from tratrac.infrastructure.export.overlay_video import OverlayVideoExporter
from tratrac.infrastructure.export.ssam_trj import read_trj
from tratrac.infrastructure.transform.records import SimilarityFunction
from tratrac.infrastructure.transform.sink import read_ego_motion
from tratrac.infrastructure.video.opencv import OpenCvVideoSource
from tratrac.operations.errors import OperationError, OutputExistsError

# Seconds of clip kept past the last TIMESTEP so its frame is included (the .trj carries
# time but not fps, so the window is set in seconds). Small over-render; bounds the output.
_TAIL_BUFFER_SECONDS = 0.5

_VIOLATION_COLOR = (0, 0, 255)  # BGR red -- stands out against the trajectory colours.
_REQUIRED_VIOLATION_COLUMNS = ("timestamp_s", "vehicle_id", "check", "centroid_x", "centroid_y")


@dataclass(frozen=True, slots=True)
class RenderRequest:
	"""Inputs for ``render_overlay``. ``checks`` restricts which violation check names are
	drawn (``None`` = every one in the CSV); ``trail`` is the trail length in frames
	(0 = whole path)."""

	video: Path
	trj: Path
	out: Path
	transforms: Path | None = None
	violations: Path | None = None
	checks: frozenset[str] | None = None
	trail: int = 0
	overwrite: bool = False


@dataclass(frozen=True, slots=True)
class RenderResult:
	"""``rendered`` is ``False`` (and nothing is written) when the ``.trj`` has no
	trajectories. ``violation_marks`` is ``None`` when no violations CSV was given."""

	rendered: bool
	timesteps: int
	violation_marks: int | None
	out: Path


class _CurrentTransform:
	"""Mutable holder so the overlay's ``transform_source`` reads the frame's transform."""

	def __init__(self) -> None:
		self.value = Transform2D.identity()

	def get(self) -> Transform2D:
		return self.value


@dataclass(frozen=True, slots=True)
class _ViolationMark:
	"""One vehicle's violations on a frame, in global-frame image coords (mapped at draw)."""

	cx: float
	cy: float
	label: str


def render_overlay(
	request: RenderRequest, *, reporter: ProgressReporter | None = None
) -> RenderResult:
	"""Draw the ``.trj``'s trajectories (and optional violations) over its source video.

	Raises ``OperationError`` for unreadable inputs or a transform that is not an
	ego-motion row, and ``OutputExistsError`` for an existing ``out`` without ``overwrite``.
	"""
	reporter = reporter or NullProgressReporter()
	out, transforms, violations = request.out, request.transforms, request.violations
	if out.exists() and not request.overwrite:
		raise OutputExistsError(out)
	try:
		recording = read_trj(request.trj)
		transforms_table = read_ego_motion(transforms) if transforms is not None else None
	except (ValueError, OSError) as exc:
		raise OperationError(str(exc)) from exc

	if not recording.frames:
		return RenderResult(rendered=False, timesteps=0, violation_marks=None, out=out)

	out.parent.mkdir(parents=True, exist_ok=True)
	# Render only the clip span the .trj covers, not the whole source -- otherwise a short
	# analysis window on a long clip would re-encode the entire video. TIMESTEPs are
	# absolute seconds (src/tratrac/infrastructure/video/TIME_WINDOW.md), so they bound the window directly; the tail buffer keeps
	# the last covered frame. Windowed frames keep their absolute index, so the
	# round(timestamp * fps) alignment below still holds.
	start_seconds = min(f.timestamp_seconds for f in recording.frames)
	end_seconds = max(f.timestamp_seconds for f in recording.frames) + _TAIL_BUFFER_SECONDS
	try:
		source = OpenCvVideoSource(
			request.video, start_seconds=start_seconds, end_seconds=end_seconds
		)
	except ValueError as exc:
		raise OperationError(str(exc)) from exc

	with source:
		fps = source.metadata.fps
		# Bucket states (and violation marks) onto absolute video frames by round(ts * fps).
		states_by_frame: dict[int, list[VehicleState]] = defaultdict(list)
		for trj_frame in recording.frames:
			states_by_frame[round(trj_frame.timestamp_seconds * fps)].extend(trj_frame.states)

		violations_by_frame: dict[int, list[_ViolationMark]] = {}
		if violations is not None:
			try:
				violations_by_frame = _parse_violations(violations, fps, request.checks)
			except (ValueError, OSError) as exc:
				raise OperationError(str(exc)) from exc

		current = _CurrentTransform()
		exporter = OverlayVideoExporter(
			out,
			source.metadata,
			scale=recording.scale,
			trail_length=request.trail,
			transform_source=current.get,
			annotate=_violation_annotator(violations_by_frame) if violations is not None else None,
		)
		with exporter:
			total = source.metadata.total_frames if source.metadata.total_frames > 0 else None
			reporter.receive(StageStarted("Rendering", total=total, unit="frame"))
			for frame in source.frames():
				function = (
					transforms_table.function_at(frame.index)
					if transforms_table is not None
					else None
				)
				if function is None:
					current.value = Transform2D.identity()
				else:
					if not isinstance(function, SimilarityFunction):
						raise OperationError(
							f"frame {frame.index}'s row in {transforms} isn't an ego-motion "
							"transform."
						)
					current.value = function.transform
				exporter.emit_frame(frame.index / fps, states_by_frame.get(frame.index, []), frame)
				reporter.receive(StageAdvanced("Rendering"))
			reporter.receive(StageFinished("Rendering"))

	return RenderResult(
		rendered=True,
		timesteps=len(recording.frames),
		violation_marks=(
			sum(len(v) for v in violations_by_frame.values()) if violations is not None else None
		),
		out=out,
	)


def _parse_violations(
	path: Path, fps: float, checks: frozenset[str] | None
) -> dict[int, list[_ViolationMark]]:
	"""Group a validate_trj.py violations CSV by absolute video frame (round(timestamp * fps)).

	Positions are kept in the CSV's (global-frame) image coordinates and mapped to the raw
	frame at draw time via the same transform the trajectories use. Multiple checks failing
	for one vehicle on one frame collapse into a single mark; ``checks`` filters by name.
	"""
	checks_by_key: dict[tuple[int, int], set[str]] = defaultdict(set)
	centroid_by_key: dict[tuple[int, int], tuple[float, float]] = {}
	with path.open(newline="") as handle:
		reader = csv.DictReader(handle)
		missing = [c for c in _REQUIRED_VIOLATION_COLUMNS if c not in (reader.fieldnames or [])]
		if missing:
			raise ValueError(f"{path}: missing columns {missing}; not a validate_trj.py CSV.")
		for row in reader:
			check = row["check"]
			if checks is not None and check not in checks:
				continue
			key = (round(float(row["timestamp_s"]) * fps), int(row["vehicle_id"]))
			checks_by_key[key].add(check)
			centroid_by_key[key] = (float(row["centroid_x"]), float(row["centroid_y"]))

	by_frame: dict[int, list[_ViolationMark]] = defaultdict(list)
	for key, names in checks_by_key.items():
		cx, cy = centroid_by_key[key]
		by_frame[key[0]].append(_ViolationMark(cx, cy, " / ".join(sorted(names))))
	return dict(by_frame)


def _violation_annotator(
	violations_by_frame: dict[int, list[_ViolationMark]],
) -> Callable[[NDArray[np.uint8], int, Transform2D], None]:
	"""Build the overlay annotate hook that draws a frame's violation marks (mapped to raw)."""

	def annotate(canvas: NDArray[np.uint8], frame_index: int, to_raw: Transform2D) -> None:
		import cv2  # lazy: keep the module import-light, matching OverlayVideoExporter

		for mark in violations_by_frame.get(frame_index, []):
			raw = to_raw.apply(Point2D(mark.cx, mark.cy))
			center = (round(raw.x), round(raw.y))
			cv2.circle(canvas, center, 16, _VIOLATION_COLOR, 2)
			cv2.putText(
				canvas,
				mark.label,
				(center[0] + 18, center[1] + 4),
				cv2.FONT_HERSHEY_SIMPLEX,
				0.5,
				_VIOLATION_COLOR,
				1,
				cv2.LINE_AA,
			)

	return annotate
