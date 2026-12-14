"""Driving-port use cases: one function per user-facing operation.

Every operation the CLI exposes (``tratrac``, ``tratrac-postprocess``,
``tratrac-preprocess estimate``/``project``, ``tratrac-render``) is a plain function
here taking a frozen request value object and returning a frozen result value object,
so any driving adapter -- the Typer CLIs, a desktop/web UI -- calls the same code with
no shell in between. Adapters own only what is specific to them: argument parsing,
interactive overwrite prompts, rendering results, translating ``OperationError`` into
their own error shape.

This package is the **shared composition root** (the one layer allowed to import
``application`` and ``infrastructure`` together): it builds the concrete adapters
(OpenCV video, YOLO detector, Parquet sink, ...) behind the ports and runs the use
case. Conventions every operation follows:

- Failures the caller can act on (bad input file, existing output, a request that
  cannot be satisfied) raise ``OperationError`` (``operations/errors.py``); a config
  that fails validation keeps raising ``ConfigError``. Nothing here prints, prompts,
  or imports ``typer``.
- Progress goes to an injected ``ProgressReporter`` (silent by default) -- the counted
  stages use the ``Stage*`` events in ``domain/progress.py``.
- Overwrite policy is a request field (``overwrite``), never a prompt: with it off, an
  existing output raises ``OutputExistsError`` before anything is written.
"""
