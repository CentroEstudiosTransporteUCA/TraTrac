"""Helpers shared by the Typer adapters."""

from __future__ import annotations

import re

_FIELD = re.compile(r"`(\w+)`")


def flag_wording(message: str) -> str:
	"""Rewrite an operation's back-quoted request-field names as this CLI's flags.

	Operations (``tratrac.operations``) are adapter-neutral, so they name request fields
	(```smoothed_record```); the CLI shows the matching flag (``--smoothed-record``).
	"""
	return _FIELD.sub(lambda m: "--" + m.group(1).replace("_", "-"), message)
