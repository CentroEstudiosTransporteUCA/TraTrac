"""Errors raised by the operations in this package."""

from __future__ import annotations

from pathlib import Path


class OperationError(Exception):
	"""An operation could not run on the given input (unreadable/invalid file, a request
	that cannot be satisfied). The message is user-presentable as-is."""


class OutputExistsError(OperationError):
	"""An output path already exists and the request did not ask to overwrite it."""

	def __init__(self, path: Path) -> None:
		super().__init__(f"{path} already exists.")
		self.path = path


def ensure_writable(path: Path, *, overwrite: bool) -> None:
	"""Raise ``OutputExistsError`` for an existing ``path`` unless ``overwrite``; otherwise
	create its parent directory so a writer can open it."""
	if path.exists() and not overwrite:
		raise OutputExistsError(path)
	path.parent.mkdir(parents=True, exist_ok=True)
