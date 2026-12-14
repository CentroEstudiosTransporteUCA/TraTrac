"""The operations are the driving-port seam: a UI (or any non-CLI adapter) calls them
directly, with no Typer in the way. These tests exercise that path -- request value
objects in, result value objects and progress events out, ``OperationError`` for every
failure -- and pin that no operation leaks a CLI concern (flag spellings, prompts)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from tratrac.application.config import ConfigError
from tratrac.domain.detection import Detection, TrackedDetection, VehicleClass
from tratrac.domain.frame import VideoMetadata
from tratrac.domain.geometry import BoundingBox
from tratrac.domain.progress import ProgressEvent, StageAdvanced, StageFinished, StageStarted
from tratrac.infrastructure.export.ssam_trj import read_trj
from tratrac.infrastructure.tracks.parquet import ParquetTrackSink
from tratrac.infrastructure.transform.records import ScaleFunction, TransformRow
from tratrac.infrastructure.transform.sink import CoordinateTransformSink, whole_canvas
from tratrac.operations.errors import OperationError, OutputExistsError
from tratrac.operations.postprocessing import PostprocessRequest, postprocess_record
from tratrac.operations.preprocessing import ProjectRequest, fit_projection
from tratrac.operations.rendering import RenderRequest, render_overlay
from tratrac.operations.tracking import check_run_config, load_run_config

_META = VideoMetadata(width=200, height=100, fps=10.0, total_frames=6)


class _Recorder:
	def __init__(self) -> None:
		self.events: list[ProgressEvent] = []

	def receive(self, event: ProgressEvent) -> None:
		self.events.append(event)


def _write_inputs(tmp_path: Path) -> tuple[Path, Path]:
	"""A one-track record moving along x, plus a scale-only transforms file for it."""
	record = tmp_path / "tracks.parquet"
	with ParquetTrackSink(record, _META) as sink:
		for frame in range(6):
			tracked = TrackedDetection(
				track_id=1,
				detection=Detection(
					bbox=BoundingBox(x=10.0 * frame + 20.0, y=50.0, width=4.0, height=2.0),
					score=0.9,
					vehicle_class=VehicleClass.CAR,
				),
			)
			sink.record(frame, [tracked])
	transforms = tmp_path / "transforms.jsonl"
	zone = whole_canvas(_META.width, _META.height)
	with CoordinateTransformSink(transforms, width=_META.width, height=_META.height) as sink:
		for frame in range(6):
			sink.record_row(TransformRow(frame, zone, ScaleFunction(1.0)))
	return record, transforms


class TestPostprocessRecord:
	def test_writes_a_trj_and_reports_what_it_did(self, tmp_path: Path) -> None:
		record, transforms = _write_inputs(tmp_path)
		out = tmp_path / "run.trj"
		reporter = _Recorder()

		result = postprocess_record(
			PostprocessRequest(tracks=record, transforms=transforms, out=out), reporter=reporter
		)

		assert result.outputs == (out,)
		assert result.frames == 6
		assert result.excluded_tracks is None  # stage not requested -> None, not 0
		assert not result.projected_to_world
		assert len(read_trj(out).frames) == 6
		# Progress arrives as domain events, never as console output.
		assert [type(e) for e in reporter.events if not isinstance(e, StageAdvanced)] == [
			StageStarted,
			StageFinished,
		]
		assert sum(e.count for e in reporter.events if isinstance(e, StageAdvanced)) == 1

	def test_requires_an_output(self, tmp_path: Path) -> None:
		record, transforms = _write_inputs(tmp_path)
		with pytest.raises(OperationError, match="at least one of `out` or `smoothed_record`"):
			postprocess_record(PostprocessRequest(tracks=record, transforms=transforms))

	def test_existing_output_needs_overwrite(self, tmp_path: Path) -> None:
		record, transforms = _write_inputs(tmp_path)
		out = tmp_path / "run.trj"
		out.write_text("old")
		request = PostprocessRequest(tracks=record, transforms=transforms, out=out)

		with pytest.raises(OutputExistsError) as excinfo:
			postprocess_record(request)
		assert excinfo.value.path == out
		assert out.read_text() == "old"  # refused before anything was written

		postprocess_record(replace(request, overwrite=True))
		assert read_trj(out).frames

	def test_unreadable_record_is_an_operation_error(self, tmp_path: Path) -> None:
		_, transforms = _write_inputs(tmp_path)
		bad = tmp_path / "bad.parquet"
		bad.write_text("not parquet")
		with pytest.raises(OperationError):
			postprocess_record(
				PostprocessRequest(tracks=bad, transforms=transforms, out=tmp_path / "o.trj")
			)


class TestFitProjection:
	def test_missing_calibration_is_an_operation_error(self, tmp_path: Path) -> None:
		_, transforms = _write_inputs(tmp_path)
		with pytest.raises(OperationError):
			fit_projection(
				ProjectRequest(transforms=transforms, calibration=tmp_path / "absent.json")
			)


class TestRenderOverlay:
	def test_existing_output_needs_overwrite(self, tmp_path: Path) -> None:
		out = tmp_path / "overlay.mp4"
		out.write_text("old")
		with pytest.raises(OutputExistsError):
			render_overlay(RenderRequest(video=tmp_path / "v.mp4", trj=tmp_path / "t.trj", out=out))


class TestCheckRunConfig:
	def test_reports_a_toml_syntax_error_as_a_problem(self, tmp_path: Path) -> None:
		config = tmp_path / "bad.toml"
		config.write_text("this is = = not toml")
		problems = check_run_config(config)
		assert len(problems) == 1
		assert problems[0].startswith("config: ")

	def test_empty_config_lists_every_missing_key(self) -> None:
		assert len(check_run_config(None)) > 1

	def test_load_run_config_raises_config_error_for_an_incomplete_config(self) -> None:
		with pytest.raises(ConfigError):
			load_run_config(None)
