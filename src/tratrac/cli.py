"""Typer CLI entry point for TraTrac.

A run is fully described by a persisted ``RunConfig`` (see
``tratrac.application.config``, whose module docstring is the schema/design reference).
There are no built-in defaults and **no per-key override flags**: every value comes
from the ``--config`` TOML, and a missing value fails the run listing exactly what is
absent. The sole flag is ``--force`` (overwrite existing outputs) — overwrite
policy is *not* a config key, since it never affects the trajectories. A complete
config replays with just ``--config``.

The run is **perception only**: it writes the track record (the raw tracked
measurements, the run's canonical output). It does not produce an SSAM ``.trj`` —
run ``tratrac-postprocess`` on the record to filter/smooth it into a ``.trj`` (src/tratrac/application/SMOOTHING.md).
This run never resolves any geometric transform itself: ``input.transforms_in``
must name a ``tratrac-preprocess estimate`` run's transforms file (which also
exported the keyframe-anchor PNGs an operator draws exclusion zones/calibration
correspondences on) — a static camera's file simply has no ego-motion rows, so
its stabilization stage is the identity. See
infrastructure/video/ego_motion_orb.py's module docstring.

Validation without running (``--check``)
=========================================

``tratrac --config run.toml --check [--json]`` validates a config and exits without
touching the pipeline — the point is to make this module the single source of truth
for validation, instead of a UI (the URBAn Tauri client) reimplementing range/coherence
rules in JS/Rust. It lives as a **flag on the single `process` command**, not a new
subcommand, keeping the config-only CLI design intact. ``--force`` is irrelevant under
``--check`` (no writes happen) and is ignored.

``--json`` emits a machine-readable report to **stdout**; without it, problems print
human-readable to stderr. Exit code ``0`` means the config is valid, ``2`` means invalid
(the same code ``ConfigError`` already uses elsewhere). The JSON shape::

    {
      "ok": false,
      "problems": [
        "detector.conf must be in [0.0, 1.0], got 1.4.",
        "input.transforms_in: file does not exist: out/highway_run3.transforms.jsonl.",
        "export.out must be a file path, not a directory: out/."
      ]
    }

``problems`` is a flat list of human strings — the same messages ``ConfigError`` and the
CLI's own guards already produce, no separate message taxonomy. A client shows them
verbatim and keys its enable/disable state off the exit code (``ok == (problems == [])``).

Three layers run, cheapest first, each gated on the previous parsing successfully:

- **L1 — TOML parse** (``load_toml``). A syntax error is a single fatal problem
  (``"config: <msg>"``); resolution can't proceed past it.
- **L2 — ``RunConfig.resolve``** (the bulk, already aggregated). Missing keys, type
  errors, ranges, and ``input.transforms_in`` existing as a file — always required, no
  ``enabled`` toggle to gate it, since ``tratrac`` never resolves scale, ego-motion, or
  a world-projection homography itself. This is exactly what a config-editor UI needs.
- **L3 — ``static_run_problems(run)``** (only reached if L1+L2 produce a ``run``): the
  post-resolve filesystem guards — video file exists, output path-types (file vs.
  directory), path collisions (``export.out`` ≠ ``run.timing_csv``). Cheap, no video
  decode. Both ``--check`` and a real run consume this same function, so both report
  every path problem aggregated in one pass rather than one-per-retry.

Deliberately **out of scope**, not silently skipped: anything that opens the video or
the network — detector checkpoint download/availability, device reachability. (GSD
scale/ego-motion/homography resolution moved out of ``tratrac`` entirely into
``tratrac-preprocess estimate``/``project``, which have no ``--check`` mode of their
own today.) These are run-time concerns, not config-shape concerns; a future
``--check-deep`` could add them, but v1 stays fast and offline enough to call on every
form edit. Also out of scope in v1: warnings for legal-but-unusual values (e.g.
``tracker.det_thresh >= detector.conf``) — errors-only for now, a ``"warnings"`` field
is a forward-compatible extension point if that's ever needed.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Annotated

import typer

from tratrac.application.config import ConfigError, RunConfig
from tratrac.infrastructure.progress.console import ConsoleProgressReporter
from tratrac.operations.errors import OperationError
from tratrac.operations.tracking import (
	RunPathsError,
	TrackingResult,
	check_run_config,
	load_run_config,
	run_tracking,
	static_run_problems,
)

app = typer.Typer(
	name="tratrac",
	help="Vehicle tracking and trajectory export for aerial video.",
	no_args_is_help=True,
)


@app.command()
def process(
	config: Annotated[
		Path | None,
		typer.Option(
			"--config",
			exists=True,
			dir_okay=False,
			readable=True,
			help="Persisted run config (TOML). Supplies every value for the run.",
		),
	] = None,
	force: Annotated[
		bool,
		typer.Option("--force/--no-force", help="Overwrite existing outputs without prompting."),
	] = False,
	check: Annotated[
		bool,
		typer.Option(
			"--check",
			help="Validate the config and exit (exit 0 valid, 2 invalid); never opens the "
			"video or writes outputs.",
		),
	] = False,
	json_output: Annotated[
		bool,
		typer.Option(
			"--json",
			help="With --check, emit a machine-readable JSON report to stdout.",
		),
	] = False,
) -> None:
	"""Track a video into a record file (run tratrac-postprocess on it to get a .trj).

	The run is driven entirely by ``--config``; the only operational flag is
	``--force`` (overwrite existing outputs without editing the config). Overwrite
	policy is not part of the config — it never affects the trajectories
	(``application/config.py``'s module docstring).

	``--check`` short-circuits to validation only: it parses the TOML, resolves the
	``RunConfig``, and runs the static filesystem guards, then reports every problem
	at once (``--json`` for a machine-readable report). It never opens the video,
	downloads a checkpoint, or writes anything — so a client can validate a config on
	every edit. ``--force``/``--json`` are irrelevant without their partner flag.

	A thin adapter over ``tratrac.operations.tracking``: this function parses flags,
	answers the overwrite prompt, shows progress and prints the summary; everything else
	is ``run_tracking``.
	"""
	if check:
		problems = check_run_config(config)
		_emit_check_report(problems, as_json=json_output)
		raise typer.Exit(code=0 if not problems else 2)

	try:
		run = load_run_config(config)
	except OperationError as exc:
		raise typer.BadParameter(str(exc)) from exc
	except ConfigError as exc:
		typer.echo(f"ERROR: {exc}", err=True)
		raise typer.Exit(code=2) from exc

	# The overwrite prompt is an interactive concern: answer it here, then hand the
	# operation an unambiguous ``overwrite``.
	try:
		result = _run_confirmed(run, force=force)
	except RunPathsError as exc:
		_emit_check_report(exc.problems, as_json=False)
		raise typer.Exit(code=2) from exc
	except OperationError as exc:
		raise typer.BadParameter(str(exc)) from exc

	typer.echo(
		f"Recorded {result.frames_processed} frames -> {result.record_path}. "
		"Run tratrac-postprocess on it to produce a .trj."
	)


def _run_confirmed(run: RunConfig, *, force: bool) -> TrackingResult:
	"""Confirm overwriting each existing output, then run with ``overwrite=True``.

	The static path guards run first so a bad config fails before any prompt.
	"""
	problems = static_run_problems(run)
	if problems:
		raise RunPathsError(problems)
	_prepare_output_path(run.export.out, force=force)
	if run.options.timing_csv is not None:
		_prepare_output_path(run.options.timing_csv, force=force)
	return run_tracking(run, reporter=ConsoleProgressReporter(), overwrite=True)


def _emit_check_report(problems: list[str], *, as_json: bool) -> None:
	"""Print a validation report: JSON to stdout, or human-readable lines to stderr."""
	if as_json:
		typer.echo(json.dumps({"ok": not problems, "problems": problems}))
		return
	if not problems:
		typer.echo("config OK")
		return
	typer.echo("ERROR: invalid run configuration:", err=True)
	for problem in problems:
		typer.echo(f"  - {problem}", err=True)


def _is_interactive() -> bool:
	"""Whether stdin can answer a prompt. False under pipes/redirects/CI.

	Wrapped (not inlined) so it is a single monkeypatch point in tests and the one
	place the CLI's interactivity assumption is named.
	"""
	return sys.stdin.isatty()


def _prepare_output_path(path: Path, *, force: bool = False) -> None:
	"""Make ``path`` writable: confirm overwrite if it exists, then create parents.

	The writers open with ``"w"``/``"wb"`` and would raise if the parent directory
	is missing. Overwrite confirmation is an interactive (CLI) concern, so it lives
	here rather than in the writers.

	``force`` skips the prompt outright. Otherwise, when the file exists and stdin
	is not a TTY (a non-interactive run), there is no way to answer the prompt, so we
	fail with an actionable error instead of letting ``click`` abort on EOF.
	"""
	if path.exists() and not force:
		if not _is_interactive():
			raise typer.BadParameter(
				f"{path} already exists and stdin is not a TTY to confirm overwrite. "
				"Re-run with --force to overwrite."
			)
		typer.confirm(f"{path} already exists. Overwrite?", abort=True)
	path.parent.mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
	app()
