"""Typer entry point for the post-process pass (``tratrac-postprocess``).

A thin adapter over ``tratrac.operations.postprocessing.postprocess_record``: it parses
flags, shows progress, prints the summary, and translates ``OperationError`` into a CLI
usage error. The operation itself -- the fixed filter/assign/project/smooth/export chain
and why its order matters -- is documented in that module.

Reads the perception run's track record (Parquet), optionally filters out whole tracks
inside exclusion zones, smooths each surviving track **once**, and writes either or both
of ``--out`` (a de-jittered SSAM ``.trj``) and ``--smoothed-record`` (image-space Parquet).
See src/tratrac/application/SMOOTHING.md, EXCLUSION_ZONES.md and WORLD_PROJECTION.md.
Rendering is a separate step: ``tratrac-render``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from tratrac.cli_common import flag_wording
from tratrac.infrastructure.progress.console import ConsoleProgressReporter
from tratrac.operations.errors import OperationError, OutputExistsError
from tratrac.operations.postprocessing import PostprocessRequest, postprocess_record

app = typer.Typer(
	name="tratrac-postprocess",
	help="Filter + smooth a track record into a de-jittered SSAM .trj (forward+RTS Kalman).",
	no_args_is_help=True,
)


@app.command()
def postprocess(
	tracks: Annotated[
		Path, typer.Argument(exists=True, dir_okay=False, help="Track record (export.out).")
	],
	transforms: Annotated[
		Path,
		typer.Option(
			"--transforms",
			exists=True,
			dir_okay=False,
			help="The tratrac-preprocess run's transforms file (estimate's --out, optionally "
			"updated by project). Maps zones/correspondences authored on any frame into the "
			"global frame by that frame's pose, and supplies the scale-or-homography rows "
			"trajectories are projected/scaled with — always required.",
		),
	],
	out: Annotated[
		Path | None,
		typer.Option(
			"--out",
			"-o",
			dir_okay=False,
			help="Output .trj path. Optional -- pass --smoothed-record instead/as well for a "
			"pixel-space output. At least one of the two is required.",
		),
	] = None,
	smoothed_record: Annotated[
		Path | None,
		typer.Option(
			"--smoothed-record",
			dir_okay=False,
			help="Output path for the de-jittered record in image-space pixels (Parquet) -- "
			"the same smoothing pass as --out, just always in raw pixels regardless of any "
			"world projection, for tools that overlay on the raw video (e.g. tratrac-fiftyone). "
			"See src/tratrac/application/SMOOTHING.md's 'Dual-space export' section. Not yet "
			"supported when --transforms' homography rows aren't invertible (a multi-zone "
			"per-plane projection).",
		),
	] = None,
	reid_merge: Annotated[
		Path | None,
		typer.Option(
			"--reid-merge",
			exists=True,
			dir_okay=False,
			help="A resolved ReID merge decision (application/reid_merge.py's resolve_merges, "
			"see infrastructure/reid/json.py); remaps track_id on the record before anything "
			"else track-lifetime-aware runs, stitching occlusion-split fragments into one track.",
		),
	] = None,
	exclusion_zones: Annotated[
		Path | None,
		typer.Option(
			"--exclusion-zones",
			exists=True,
			dir_okay=False,
			help="Sidecar JSON of image-space ROI polygons; tracks mostly inside are dropped.",
		),
	] = None,
	link_zones: Annotated[
		Path | None,
		typer.Option(
			"--link-zones",
			exists=True,
			dir_okay=False,
			help="Sidecar JSON of image-space Link ID polygons (src/tratrac/domain/road_graph.py); "
			"surviving observations are classified per-frame and stamped onto VehicleState.link_id.",
		),
	] = None,
	lane_zones: Annotated[
		Path | None,
		typer.Option(
			"--lane-zones",
			exists=True,
			dir_okay=False,
			help="Sidecar JSON of image-space Lane ID polygons (src/tratrac/domain/road_graph.py); "
			"surviving observations are classified per-frame and stamped onto VehicleState.lane_id.",
		),
	] = None,
	footprint: Annotated[
		Path | None,
		typer.Option(
			"--footprint",
			exists=True,
			dir_okay=False,
			help="Segmentation footprint sidecar (Group D1, infrastructure/tracks/footprint_parquet.py "
			"-- a polygon per (track_id, frame_index)); replaces bbox/OBB-derived Dimensions with "
			"mask-derived ones before smoothing, for observations it covers.",
		),
	] = None,
	exclusion_min_fraction: Annotated[
		float,
		typer.Option(
			"--exclusion-min-fraction",
			help="Drop a track when this fraction of its observations are inside a zone, (0, 1].",
		),
	] = 0.5,
	pos_noise: Annotated[
		float,
		typer.Option("--pos-noise", help="Measurement-noise std in px (detector center jitter)."),
	] = 2.0,
	jerk: Annotated[
		float,
		typer.Option("--jerk", help="Process jerk spectral density; higher = more responsive."),
	] = 20.0,
	timestep_precision: Annotated[
		float,
		typer.Option(
			"--timestep-precision",
			help="Min seconds between exported TIMESTEPs; 0 = every frame. Thins only the .trj "
			"output (the record keeps every frame).",
		),
	] = 0.0,
	force: Annotated[
		bool, typer.Option("--force/--no-force", help="Overwrite existing outputs.")
	] = False,
) -> None:
	"""Filter (optional) + smooth TRACKS into --out (.trj) and/or --smoothed-record (Parquet).

	Each optional input (--footprint, --reid-merge, --exclusion-zones, --link-zones,
	--lane-zones) adds one stage to ``postprocess_record``'s fixed chain; see its
	docstring for the order and why it cannot be reshuffled.
	"""
	request = PostprocessRequest(
		tracks=tracks,
		transforms=transforms,
		out=out,
		smoothed_record=smoothed_record,
		reid_merge=reid_merge,
		exclusion_zones=exclusion_zones,
		link_zones=link_zones,
		lane_zones=lane_zones,
		footprint=footprint,
		exclusion_min_fraction=exclusion_min_fraction,
		pos_noise=pos_noise,
		jerk=jerk,
		timestep_precision=timestep_precision,
		overwrite=force,
	)
	try:
		result = postprocess_record(request, reporter=ConsoleProgressReporter())
	except OutputExistsError as exc:
		raise typer.BadParameter(f"{exc.path} already exists; pass --force to overwrite.") from exc
	except OperationError as exc:
		raise typer.BadParameter(flag_wording(str(exc))) from exc

	notes = []
	if result.footprint_replaced is not None:
		notes.append(
			f"replaced dimensions for {result.footprint_replaced} observations from footprints"
		)
	if result.reid_merged is not None:
		notes.append(f"merged {result.reid_merged} ReID track ids")
	if result.excluded_tracks is not None:
		notes.append(f"dropped {result.excluded_tracks} excluded tracks")
	if result.link_assignments is not None:
		notes.append(f"assigned link ids to {result.link_assignments} observations")
	if result.lane_assignments is not None:
		notes.append(f"assigned lane ids to {result.lane_assignments} observations")
	if result.projected_to_world:
		notes.append("projected to world coordinates")
	note = f", {', '.join(notes)}" if notes else ""
	outputs = ", ".join(str(p) for p in result.outputs)
	typer.echo(
		f"Post-processed {tracks} -> {outputs} "
		f"({result.frames} frames, pos_noise={result.pos_noise:g}, jerk={result.jerk:g}{note})."
	)


if __name__ == "__main__":
	app()
