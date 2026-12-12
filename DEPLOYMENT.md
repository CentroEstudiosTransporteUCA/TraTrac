# Container deployment (Podman)

The deployment image is built and run with **Podman**, not Docker. The build recipe keeps the
conventional filename `Dockerfile` (Podman/Buildah read it as-is, along with `.dockerignore`);
only the tooling that builds and runs it is Podman.

A multi-stage build: a `-devel` base (compilers/headers) for the build stage, a matching
`-runtime` base (no build tools, smaller) for the final stage, copying over only the built
virtualenv/artifacts — this pattern is cited as cutting image size by roughly 60% versus a
single-stage devel image.

- **Build stage**: `docker.io/pytorch/pytorch:2.12.0-cuda13.0-cudnn9-devel` (matches this project's
  `torch>=2.12.0` pin and the `cu130` CUDA index that resolves for it — see `pyproject.toml`),
  `uv sync` with `[tool.uv.sources]` rewritten at build time (via `sed`, visible in the
  `Dockerfile`, not baked into the checked-in `pyproject.toml`) to point at the CUDA
  torch/torchvision index instead of the CPU one this repo defaults to for local dev — the same
  manual-edit decision this project always uses for the CPU→CUDA swap (see `CLAUDE.md`
  Dependency Notes), reused for deployment rather than dev, and deliberately not a `uv` extras
  approach (bare `uv sync`/`uv run` silently resolving to CUDA would be exactly as unsafe in the
  image's own dev-facing commands as it was found to be locally — the CUDA base image itself,
  not an extra flag, is what makes this build unambiguously GPU-bound).
- **Runtime stage**: the matching `-runtime` base, `COPY --from=build` the built `.venv` +
  `src/` (the venv's editable-install `.pth` needs the source tree present, not just the venv),
  no compiler toolchain or `uv` binary shipped.

Not designed here: which CUDA/cuDNN version to pin for the actual deployment GPU (this picks the
version already validated for local dev, not a specific deployment target — re-pin if they
differ).

## Build

```sh
podman build -t tratrac .
```

The base-image `ARG`s in the `Dockerfile` are **fully qualified** (`docker.io/pytorch/pytorch:…`,
`ghcr.io/astral-sh/uv:…`). Podman doesn't silently assume Docker Hub for a short name like
`pytorch/pytorch`: depending on `registries.conf` it either prompts or fails. Keep any new image
reference fully qualified. To try a different PyTorch/CUDA pair without editing the file:

```sh
podman build -t tratrac \
	--build-arg PYTORCH_DEVEL_IMAGE=docker.io/pytorch/pytorch:<tag>-devel \
	--build-arg PYTORCH_RUNTIME_IMAGE=docker.io/pytorch/pytorch:<tag>-runtime .
```

The `# syntax=docker/dockerfile:1` line at the top of the `Dockerfile` is a BuildKit directive;
Buildah ignores it, which is harmless here (the file uses no BuildKit-only features).

## GPU access (CDI)

Podman exposes NVIDIA GPUs through the **Container Device Interface**, not a `--gpus` flag:

1. Install the NVIDIA Container Toolkit and generate the CDI spec:
   - NixOS: `hardware.nvidia-container-toolkit.enable = true;` in the system configuration
     (generates the spec automatically on boot).
   - Other distros: install `nvidia-container-toolkit`, then
     `sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml`.
2. Check the device is visible: `nvidia-ctk cdi list` should list `nvidia.com/gpu=all`.
3. Smoke-test from inside the image:
   ```sh
   podman run --rm --device nvidia.com/gpu=all --entrypoint python tratrac \
   	-c "import torch; print(torch.cuda.is_available())"
   ```

## Run

The image's entrypoint is `tratrac`; mount a directory holding the video, the run config, the
transforms file, and the output location, and point the config's paths at the mount:

```sh
podman run --rm --device nvidia.com/gpu=all \
	-v "$PWD/data:/data:Z" \
	tratrac --config /data/run.toml
```

`:Z` relabels the volume for SELinux hosts; it's a no-op where SELinux isn't enabled (e.g.
NixOS). Rootless Podman maps your user to root inside the container, so files written to the
mount come out owned by your user on the host — no `--user` juggling needed. The other scripts
(`tratrac-preprocess`, `tratrac-postprocess`, `tratrac-render`) run the same way with
`--entrypoint <script>`.

## Licensing

`boxmot`/`ultralytics` are AGPL-3.0; TraTrac is GPL-3.0, and GPLv3 §13 explicitly permits the
combination (see `CLAUDE.md` Dependency Notes). A deployed image does carry AGPL's own
network-interaction clause if the image is ever offered as a hosted/network service, which a
container build is a plausible step toward.

## Not build-tested

The `pytorch/pytorch` devel/runtime tag pair and the `ghcr.io/astral-sh/uv` version pin were
both confirmed to exist via their registries' own APIs, but an actual `podman build` (and the
CDI GPU run above) has not been run yet — run both before trusting this in a real deployment.
