# Strata for AMD Instinct MI210 on ROCm 10

A Docker image and a compose setup that build [Strata](https://github.com/Niko1221/Strata), an open-source (MIT) inference engine, for the **AMD Instinct MI210** (gfx90a) on **ROCm 10.2**. It serves an OpenAI- and Anthropic-compatible API for:

| Model | Status on the MI210 |
|---|---|
| **Qwen3.8-Flash-Next** (`UD-IQ3_XXS`, 262,144-token context, image input, MTP draft layer) | Runs on the GPU. See [Measured](#measured) |
| **Inkling-2-Mini** | **Experimental.** CPU backend only. See [Inkling-2-Mini](#inkling-2-mini) |

> **Unofficial.** Strata publishes no build for AMD Instinct cards, and neither Strata's maintainers nor AMD support this configuration. This project is not affiliated with Strata, AMD, Qwen or Thinking Machines. It builds Strata's **official source** at a pinned release: no forks, no prebuilt binaries.

## How it works

Strata documents one source build for wave64 AMD cards, the gfx906 (MI50/MI60) "compatibility layer". The MI210 is also a wave64 card. This image runs that same build with the MI210's architecture named instead (`-DSTRATA_HIP_GFX906=ON -DCMAKE_HIP_ARCHITECTURES=gfx90a`). Up to Strata v0.2.16 this needed two missing CUDA-to-HIP aliases. Upstream has added them since, and the Dockerfile checks that they're still there.

## Requirements

- One or more AMD Instinct MI210 (64 GB). Other gfx90a cards (MI250, MI250X) should work but are untested.
- Linux with the `amdgpu` kernel driver (`/dev/kfd` present). No ROCm install is needed on the host: the image carries ROCm 10.2.
- Docker with the compose plugin.
- At least 64 GB of RAM for Qwen. Its 28.8 GB embedding table is kept in host RAM.
- About 120 GB of disk for the image and the model files.

## Quick start

```bash
git clone https://github.com/WiLine-Edge-Cloud/strata-rocm-mi210.git && cd strata-rocm-mi210
scripts/check-host.sh                                 # is this machine ready? (read-only)
scripts/init.sh                                       # .env and a random API key
docker compose build                                  # 30 to 60 minutes
docker compose --profile download run --rm models     # Qwen: about 60 GB
docker compose up -d                                  # first start builds a 1.4 GB pack, then about 90 s
scripts/smoke-test.sh                                 # health, model list, one streamed answer
```

To call the API from a client:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Authorization: Bearer $(cat secrets/api-key)" -H "Content-Type: application/json" \
  -d '{"model":"qwen3.8-Flash","messages":[{"role":"user","content":"Hello"}]}'
```

The endpoints are `/v1/chat/completions`, `/v1/messages` (Anthropic format), `/v1/models`, `/health` (no key needed), `/metrics` and `/metrics/prometheus`.

To build without compose:

```bash
docker build -t strata-rocm-mi210:v0.2.33-rocm10.2.0 -f docker/Dockerfile docker/
```

The build arguments are `GPU_ARCH` (default `gfx90a`), `ROCM_VERSION`, `STRATA_TAG` with `STRATA_COMMIT`, `BUILD_JOBS`, and `INKLING` (`cpu` or `off`).

## MTP draft layer (Qwen)

With the model's MTP (multi-token prediction) draft layer, Strata proposes several tokens per step and the target model checks them. Strata doesn't use the llama.cpp draft-head GGUF. Instead it builds its own draft layer from the original checkpoint: it downloads only the 31 `mtp.*` tensors (about 6 GB) at a pinned revision and checks each against a SHA-256. Run this once:

```bash
docker compose run --rm --entrypoint strata-prepare-mtp qwen
docker compose restart qwen          # the log now says "MTP draft layer: on"
```

The result is in `data/mtp/rt/`. Set `STRATA_MTP=off` to run without it.

## Inkling-2-Mini

Strata runs Inkling-2-Mini on a separate engine, `strata-inkling`. Its GPU backends are NVIDIA CUDA and a **wave32** RDNA HIP backend, so neither runs on a wave64 Instinct card, and the gfx906 compatibility layer doesn't cover it yet. For now this image builds `strata-inkling` with its **CPU backend**. That proves the image, the model files and the API end to end, but it is slow.

Running Inkling on the MI210's GPU needs a port of its kernels to wave64. That work is tracked in [docs/VALIDATION.md](docs/VALIDATION.md).

```bash
# .env:  COMPOSE_PROFILES=inkling   DOWNLOAD=inkling
docker compose --profile download run --rm models
docker compose up -d
```

## Configuration

Every setting is in [`.env.example`](.env.example), with a comment explaining it. The main ones:

| Setting | Default | Meaning |
|---|---|---|
| `COMPOSE_PROFILES` | `qwen` | Which model runs: `qwen` or `inkling` |
| `GPU_RENDER` | `/dev/dri/renderD128` | Render node of the MI210 to use (`ls -l /dev/dri/by-path/`) |
| `QWEN_CTX_SIZE` | `262144` | Context length |
| `STRATA_KV` | `int8` | KV cache storage: `int8`, `fp16`, `q4_0`, `k8v4` |
| `STRATA_MTP` | `auto` | Use the MTP draft layer once it's prepared |
| `STRATA_VISION` | `gpu` | Image input: `gpu`, `cpu` or `off` |
| `STRATA_REASONING_EFFORT` / `_BUDGET_TOKENS` | `medium` / `4096` | Default thinking level and cap for requests that set neither |
| `STRATA_CPUS` | all | CPU cores for this server. Set it when several servers share a machine |
| `BIND_IP` | `127.0.0.1` | The API is plain HTTP. Put HTTPS and a firewall in front before exposing it |

**Several GPUs.** Run one server per GPU. Copy the `qwen` service in `compose.yaml` and give the copy its own `GPU_RENDER`, `cpuset`, port and `STRATA_NAME`. One `embed-cache` serves all of them.

## Measured

These numbers are from Strata **v0.2.16** on one MI210 with ROCm 10.2.0, `UD-IQ3_XXS`, a 262,144-token context, int8 KV and **no** MTP layer. Strata v0.2.33 with MTP is still to be measured (see [docs/VALIDATION.md](docs/VALIDATION.md)).

| | Result |
|---|---|
| Generation at 10k / 30k / 100k / 242k tokens of context | 58.4 / 59.4 / 56.5 / 52.6 tok/s |
| Prompt reading at 30k / 100k / 242k | 1,278 / 1,209 / 981 tok/s |
| GPU memory in use, every expert resident | 57,100 of 65,520 MiB (58,530 with the GPU picture reader) |
| Start-up | about 90 s |

For comparison, upstream llama.cpp on the same card and files runs at 52 tok/s with short prompts and 25 to 27 tok/s at 242k tokens.

## Repository layout

```
docker/Dockerfile        builds Strata for gfx90a: Qwen engine, picture readers, strata-inkling (CPU)
docker/entrypoint.sh     starts one server from environment variables
docker/prepare-mtp.sh    builds the MTP draft layer (strata-prepare-mtp in the image)
compose.yaml             server, embedding cache, download job
scripts/                 init, host check, model download, smoke test, embedding lock
docs/VALIDATION.md       the test plan, and what has and has not been verified
```

## License

This repository is under the MIT license (see [LICENSE](LICENSE)). Strata is MIT. The model weights come under their own licenses from their publishers, and you download them yourself. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
