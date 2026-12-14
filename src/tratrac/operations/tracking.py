"""The perception run (``tratrac``): config validation and the track-recording operation.

``run_tracking`` is the whole ``tratrac`` command minus argument parsing and prompting:
it opens the (windowed) video, builds the detector/tracker/stabilizer behind their
ports, wraps them in step timing when ``run.timing_csv`` is set, and drives
``TrajectoryPipeline`` into a ``ParquetTrackSink``. It is perception only -- the track
record is its sole output; see ``tratrac.cli``'s module docstring for what runs after.

``check_run_config`` is the single source of truth for validating a persisted config
without running it (the ``--check`` mode, and what a config-editor UI calls on every
edit): three layers, cheapest first -- TOML parse, ``RunConfig.resolve``, then the
static filesystem guards (``static_run_problems``) -- aggregated into one problem list.
It never opens the video or downloads a checkpoint.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tratrac.application.config import (
	ConfigError,
	DetectorChoice,
	DetectorConfig,
	RunConfig,
)
from tratrac.application.pipeline import TrajectoryPipeline
from tratrac.application.stabilization import EgoMotionStabilizer
from tratrac.domain.ports import (
	DetectionStabilizer,
	Detector,
	EgoMotionEstimator,
	ProgressReporter,
	TimingSink,
	Tracker,
	TrackSink,
)
from tratrac.infrastructure.config.toml import load_toml
from tratrac.infrastructure.detection.rt_detr import RtDetrDetector
from tratrac.infrastructure.detection.yolo_obb import YoloObbDetector
from tratrac.infrastructure.detection.yolov8_visdrone import YoloV8VisDroneDetector
from tratrac.infrastructure.timing.csv import CsvTimingSink
from tratrac.infrastructure.timing.decorators import (
	TimedDetector,
	TimedEgoMotion,
	TimedStabilizer,
	TimedTracker,
	TimedTrackSink,
)
from tratrac.infrastructure.tracking.boxmot_bot_sort import BoxmotBotSortTracker
from tratrac.infrastructure.tracks.parquet import ParquetTrackSink
from tratrac.infrastructure.transform.sink import PrecomputedEgoMotionEstimator, read_ego_motion
from tratrac.infrastructure.video.opencv import OpenCvVideoSource
from tratrac.operations.errors import OperationError, ensure_writable


class RunPathsError(OperationError):
	"""The run's filesystem guards failed (missing video/transforms, bad output paths).

	Carries every problem found, like ``ConfigError``, so a caller reports them at once.
	"""

	def __init__(self, problems: list[str]) -> None:
		self.problems = list(problems)
		super().__init__("; ".join(problems))


@dataclass(frozen=True, slots=True)
class TrackingResult:
	"""What a tracking run produced."""

	frames_processed: int
	record_path: Path


def load_run_config(path: Path | None) -> RunConfig:
	"""Read and resolve a persisted run config (``None`` resolves an empty one, which
	fails listing every missing key).

	Raises ``OperationError`` for an unreadable/unparseable TOML and ``ConfigError`` for a
	config that does not resolve.
	"""
	file_values: dict[str, Any] = {}
	if path is not None:
		try:
			file_values = load_toml(path)
		except ValueError as exc:
			raise OperationError(str(exc)) from exc
	return RunConfig.resolve(file_values, {})


def check_run_config(path: Path | None) -> list[str]:
	"""Validate a persisted config without running it; ``[]`` means valid.

	Layers, cheapest first, each gated on the previous succeeding: TOML parse, then
	``RunConfig.resolve`` (the schema), then ``static_run_problems`` (the path guards).
	"""
	file_values: dict[str, Any] = {}
	if path is not None:
		try:
			file_values = load_toml(path)
		except ValueError as exc:
			return [f"config: {exc}"]
	try:
		run = RunConfig.resolve(file_values, {})
	except ConfigError as exc:
		return list(exc.problems)
	return static_run_problems(run)


def static_run_problems(run: RunConfig) -> list[str]:
	"""Path problems detectable without opening the video, collected (not raised).

	The post-resolve guards that need only the filesystem (existence, path-type) or
	pure path-collision arithmetic -- the layer that complements ``RunConfig.resolve``'s
	schema checks. Returned as a list so both the run and ``check_run_config`` report them
	aggregated rather than one failure per re-run. The video decode and checkpoint
	download stay out (those are run-time, not config-shape, concerns).
	"""
	problems: list[str] = []
	if not run.input.video.is_file():
		problems.append(f"input.video {run.input.video} does not exist or is not a file.")
	if not run.input.transforms_in.is_file():
		problems.append(
			f"input.transforms_in {run.input.transforms_in} does not exist or is not a file "
			"-- run tratrac-preprocess first."
		)
	# Path-type guards the per-key flags used to enforce (dir_okay/file_okay) before they
	# were removed (application/config.py's module docstring): file outputs must not be
	# directories -- caught here cleanly rather than as an opaque writer error later.
	for label, path in (
		("export.out", run.export.out),
		("run.timing_csv", run.options.timing_csv),
	):
		if path is not None and path.is_dir():
			problems.append(f"{label} must be a file path, not a directory: {path}.")
	if (
		run.options.timing_csv is not None
		and run.export.out.resolve() == run.options.timing_csv.resolve()
	):
		problems.append("run.timing_csv must differ from export.out.")
	return problems


def run_tracking(
	run: RunConfig,
	*,
	reporter: ProgressReporter | None = None,
	overwrite: bool = False,
) -> TrackingResult:
	"""Track ``run.input.video`` into the track record at ``run.export.out``.

	Raises ``RunPathsError`` when the static path guards fail, ``OutputExistsError`` when
	an output exists and ``overwrite`` is off (checked before the video is opened, so a
	refused run costs nothing), and ``OperationError`` for a transforms file or video
	window that cannot be used.
	"""
	problems = static_run_problems(run)
	if problems:
		raise RunPathsError(problems)
	ensure_writable(run.export.out, overwrite=overwrite)
	if run.options.timing_csv is not None:
		ensure_writable(run.options.timing_csv, overwrite=overwrite)

	try:
		ego_motion_table = read_ego_motion(run.input.transforms_in)
	except (ValueError, OSError) as exc:
		raise OperationError(str(exc)) from exc

	with open_video(
		run.input.video,
		start_seconds=run.window.start_seconds,
		end_seconds=run.window.end_seconds,
		process_fps=run.input.process_fps or None,
	) as source:
		# Coordinate stabilization (MVP1.9, see ego_motion_orb.py's module docstring): the
		# detector and tracker run on the raw frame; the ego-motion transform is applied to
		# the detections (not the pixels) inside the pipeline. `tratrac` never estimates
		# ego-motion itself -- `input.transforms_in` (a `tratrac-preprocess estimate` run's
		# output, "Detector-free ego-motion") is always required, so this run's single
		# detector pass never runs ORB. A static camera's file simply has no ego-motion
		# rows, so `PrecomputedEgoMotionEstimator` returns the identity for every frame --
		# `EgoMotionStabilizer` applying an identity is a no-op, so both are constructed
		# unconditionally rather than branching on whether the file happens to have rows.
		ego_motion: EgoMotionEstimator = PrecomputedEgoMotionEstimator(ego_motion_table)
		det: Detector = build_detector(run.detector, device=run.runtime.device)
		# We always stabilize coordinates ourselves now (even if the stage turns out to be
		# the identity), so BoT-SORT's own camera-motion compensation is always disabled --
		# running both would risk double-correcting the same boxes.
		# is_obb is decided from the run's detector choice up front (Group A5/A9): boxmot
		# infers the det-array layout from only the first non-empty frame, which would
		# silently lock in AABB mode if that frame happened to have no detections.
		tracker: Tracker = BoxmotBotSortTracker(
			source.metadata,
			det_thresh=run.tracker.det_thresh,
			compensate_camera_motion=False,
			is_obb=run.detector.name is DetectorChoice.YOLO_OBB,
		)
		stabilizer: DetectionStabilizer = EgoMotionStabilizer()
		with timing_sink(run.options.timing_csv) as sink:
			# Per-step timing wraps each port once per frame (src/tratrac/infrastructure/timing/STEP_TIMING.md).
			if sink is not None:
				det = TimedDetector(det, sink)
				tracker = TimedTracker(tracker, sink)
				ego_motion = TimedEgoMotion(ego_motion, sink)
				stabilizer = TimedStabilizer(stabilizer, sink)
			# The track record is the run's output. The pipeline owns its lifecycle
			# (open on enter, close on exit), so it is passed unopened.
			track_sink: TrackSink = ParquetTrackSink(run.export.out, source.metadata)
			if sink is not None:
				track_sink = TimedTrackSink(track_sink, sink)
			pipeline = TrajectoryPipeline(
				video=source,
				detector=det,
				tracker=tracker,
				sink=track_sink,
				reporter=reporter,
				stabilizer=stabilizer,
				ego_motion=ego_motion,
			)
			frames = pipeline.run()
	return TrackingResult(frames_processed=frames, record_path=run.export.out)


@contextmanager
def open_video(
	video: Path,
	*,
	start_seconds: float | None,
	end_seconds: float | None,
	process_fps: float | None,
) -> Iterator[OpenCvVideoSource]:
	"""Open the (optionally windowed, optionally rate-capped) video source.

	Translates range ``ValueError``s raised while opening -- e.g. a start past the
	video's end -- into ``OperationError``. Exceptions from the processing body pass
	through untouched.
	"""
	with ExitStack() as stack:
		try:
			source = OpenCvVideoSource(
				video,
				start_seconds=start_seconds,
				end_seconds=end_seconds,
				process_fps=process_fps,
			)
			stack.enter_context(source)
		except ValueError as exc:
			raise OperationError(str(exc)) from exc
		yield source


def build_detector(detector: DetectorConfig, *, device: str) -> Detector:
	if detector.name is DetectorChoice.RT_DETR:
		return RtDetrDetector(
			checkpoint=detector.checkpoint,
			device=device,
			score_threshold=detector.conf,
		)
	if detector.name is DetectorChoice.YOLOV8_VISDRONE:
		return YoloV8VisDroneDetector(
			repo_id=detector.checkpoint,
			filename=detector.filename,
			device=device,
			score_threshold=detector.conf,
		)
	if detector.name is DetectorChoice.YOLO_OBB:
		return YoloObbDetector(
			checkpoint=detector.checkpoint,
			device=device,
			score_threshold=detector.conf,
		)
	raise ValueError(f"Unknown detector choice: {detector.name}")


@contextmanager
def timing_sink(path: Path | None) -> Iterator[TimingSink | None]:
	"""Yield a CSV timing sink when a path is given, else ``None`` (timing off)."""
	if path is None:
		yield None
		return
	with CsvTimingSink(path) as sink:
		yield sink
