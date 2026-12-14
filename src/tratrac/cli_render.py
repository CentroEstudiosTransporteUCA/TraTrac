"""Typer entry point for the trajectory renderer (``tratrac-render``).

A thin adapter over ``tratrac.operations.rendering.render_overlay``: it parses flags,
shows progress, prints the summary and translates ``OperationError`` into a CLI usage
error. What the render does (frame alignment, violation marks, ego-motion un-mapping) is
documented there.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from tratrac.cli_common import flag_wording
from tratrac.infrastructure.progress.console import ConsoleProgressReporter
from tratrac.operations.errors import OperationError, OutputExistsError
from tratrac.operations.rendering import RenderRequest, render_overlay

app = typer.Typer(
	name="tratrac-render",
	help="Render an SSAM .trj's trajectories (and optional violations) over its source clip.",
	no_args_is_help=True,
)


@app.command()
def render(
	video: Annotated[
		Path, typer.Argument(exists=True, dir_okay=False, help="Source clip the .trj was run on.")
	],
	trj: Annotated[
		Path,
		typer.Option("--trj", exists=True, dir_okay=False, help="SSAM .trj to draw."),
	],
	out: Annotated[
		Path, typer.Option("--out", "-o", dir_okay=False, help="Overlay video output (mp4).")
	],
	transforms: Annotated[
		Path | None,
		typer.Option(
			"--transforms",
			dir_okay=False,
			help="The tratrac-preprocess run's transforms file (--out); maps global-frame coords "
			"back onto the raw video for an ego-motion run. Omit for a non-stabilized run.",
		),
	] = None,
	violations: Annotated[
		Path | None,
		typer.Option(
			"--violations",
			exists=True,
			dir_okay=False,
			help="validate_trj.py violations CSV; marks each non-compliant instance in red.",
		),
	] = None,
	checks: Annotated[
		str | None,
		typer.Option(
			"--checks",
			help="Comma-separated subset of violation check names to draw (default: all in the CSV).",
		),
	] = None,
	trail: Annotated[
		int, typer.Option("--trail", help="Trail length in frames; 0 = whole path.")
	] = 0,
	force: Annotated[
		bool, typer.Option("--force/--no-force", help="Overwrite an existing output.")
	] = False,
) -> None:
	"""Draw TRJ's trajectories (and optional --violations) over VIDEO into an overlay --out."""
	request = RenderRequest(
		video=video,
		trj=trj,
		out=out,
		transforms=transforms,
		violations=violations,
		checks=(frozenset(c.strip() for c in checks.split(",") if c.strip()) if checks else None),
		trail=trail,
		overwrite=force,
	)
	try:
		result = render_overlay(request, reporter=ConsoleProgressReporter())
	except OutputExistsError as exc:
		raise typer.BadParameter(f"{exc.path} already exists; pass --force to overwrite.") from exc
	except OperationError as exc:
		raise typer.BadParameter(flag_wording(str(exc))) from exc

	if not result.rendered:
		typer.echo(f"{trj} has no trajectories; nothing to render.")
		return
	violation_note = (
		f", {result.violation_marks} violation marks" if result.violation_marks is not None else ""
	)
	typer.echo(
		f"Rendered {trj} over {video} -> {out} "
		f"({result.timesteps} timesteps, trail={trail or 'full'}{violation_note})."
	)


if __name__ == "__main__":
	app()
