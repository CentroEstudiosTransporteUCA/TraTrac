"""Typer entry point for the pre-pass that resolves every geometric transform
(``tratrac-preprocess``).

A thin adapter over ``tratrac.operations.preprocessing``: ``estimate`` is
``estimate_transforms`` and ``project`` is ``fit_projection``. This module only parses
flags, shows progress, prints the summary and translates ``OperationError`` into a CLI
usage error; what each subcommand does, and why, is documented there.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from tratrac.cli_common import flag_wording
from tratrac.infrastructure.progress.console import ConsoleProgressReporter
from tratrac.operations.errors import OperationError, OutputExistsError
from tratrac.operations.preprocessing import (
	EstimateRequest,
	ProjectRequest,
	estimate_transforms,
	fit_projection,
)

app = typer.Typer(
	name="tratrac-preprocess",
	help="Resolve every geometric transform (ego-motion, scale, world projection) "
	"before the main run.",
	no_args_is_help=True,
)


@app.command()
def estimate(
	video: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="The clip to walk.")],
	out: Annotated[
		Path,
		typer.Option("--out", "-o", dir_okay=False, help="The transforms sidecar (JSONL)."),
	],
	background_zones: Annotated[
		Path | None,
		typer.Option(
			"--background-zones",
			exists=True,
			dir_okay=False,
			help="Operator-authored background_zones.json (an external tool draws these on "
			"the video, same role as calibration.json/zones.json today — see "
			"infrastructure/video/ego_motion_orb.py's module docstring). Omit for a static camera: no "
			"ego-motion rows are written, only the per-frame scale rows.",
		),
	] = None,
	anchors_dir: Annotated[
		Path | None,
		typer.Option(
			"--anchors-dir",
			file_okay=False,
			help="Directory for keyframe-anchor PNGs (draw --calibration/--exclusion-zones "
			"correspondences on these; poses come from --out by frame index, not from a "
			"separate manifest — see src/tratrac/application/EXCLUSION_ZONES.md). Only "
			"meaningful (and only produced) alongside --background-zones.",
		),
	] = None,
	meters_per_pixel: Annotated[
		float | None,
		typer.Option("--meters-per-pixel", help="Direct GSD metres-per-pixel calibration."),
	] = None,
	drone_model: Annotated[
		str | None,
		typer.Option("--drone-model", help="Drone model (calibration/drone_specs registry)."),
	] = None,
	altitude_m: Annotated[
		float | None, typer.Option("--altitude-m", help="Altitude AGL in metres.")
	] = None,
	srt: Annotated[
		Path | None,
		typer.Option("--srt", exists=True, dir_okay=False, help="DJI .SRT sidecar for altitude."),
	] = None,
	n_features: Annotated[
		int, typer.Option("--n-features", help="ORB keypoints per frame.")
	] = 2000,
	match_ratio: Annotated[
		float, typer.Option("--match-ratio", help="Lowe ratio test, (0, 1); lower = stricter.")
	] = 0.75,
	min_matches: Annotated[
		int, typer.Option("--min-matches", help="Minimum good matches to fit a transform.")
	] = 10,
	ransac_threshold: Annotated[
		float, typer.Option("--ransac-threshold", help="RANSAC reprojection threshold, px.")
	] = 3.0,
	min_anchor_overlap: Annotated[
		float,
		typer.Option(
			"--min-anchor-overlap",
			help="Re-anchor the keyframe when less than this fraction stays in view, (0, 1).",
		),
	] = 0.6,
	force: Annotated[
		bool, typer.Option("--force/--no-force", help="Overwrite existing outputs.")
	] = False,
) -> None:
	"""Walk VIDEO once and write its ego-motion + scale rows (+ anchor PNGs)."""
	request = EstimateRequest(
		video=video,
		out=out,
		background_zones=background_zones,
		anchors_dir=anchors_dir,
		meters_per_pixel=meters_per_pixel,
		drone_model=drone_model,
		altitude_m=altitude_m,
		srt=srt,
		n_features=n_features,
		match_ratio=match_ratio,
		min_matches=min_matches,
		ransac_threshold=ransac_threshold,
		min_anchor_overlap=min_anchor_overlap,
		overwrite=force,
	)
	try:
		result = estimate_transforms(request, reporter=ConsoleProgressReporter())
	except OutputExistsError as exc:
		raise typer.BadParameter(f"{exc.path} already exists; pass --force to overwrite.") from exc
	except OperationError as exc:
		raise typer.BadParameter(flag_wording(str(exc))) from exc

	typer.echo(
		f"Estimated {result.frames} frames -> {result.out} (scale={result.scale} m/px"
		f"{f', anchors: {result.anchors_dir}' if result.anchors_dir is not None else ''}). "
		"Point tratrac's input.transforms_in at the transforms file."
	)


@app.command()
def project(
	transforms: Annotated[
		Path,
		typer.Option(
			"--transforms", exists=True, dir_okay=False, help="The estimate run's transforms file."
		),
	],
	calibration: Annotated[
		Path,
		typer.Option(
			"--calibration",
			exists=True,
			dir_okay=False,
			help="World-projection calibration JSON (image<->world ground correspondences), "
			"authored against estimate's anchor PNGs.",
		),
	],
	plane_zones: Annotated[
		Path | None,
		typer.Option(
			"--plane-zones",
			exists=True,
			dir_okay=False,
			help="Sidecar JSON of image-space elevation-plane polygons (MVP3, "
			"src/tratrac/domain/road_graph.py). Fits one homography per plane (grouping "
			"correspondences by which plane zone they classify into) instead of one for "
			"the whole scene, for scenes with grade separation (bridges, overpasses, ramps).",
		),
	] = None,
) -> None:
	"""Fit a world-projection homography and append it to --transforms."""
	try:
		result = fit_projection(
			ProjectRequest(transforms=transforms, calibration=calibration, plane_zones=plane_zones)
		)
	except OperationError as exc:
		raise typer.BadParameter(flag_wording(str(exc))) from exc
	typer.echo(f"Projected {result.frames} frames -> {result.transforms}.")


if __name__ == "__main__":
	app()
