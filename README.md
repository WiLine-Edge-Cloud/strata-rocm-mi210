# Strata for AMD Instinct MI210 on ROCm 10

A Dockerfile that builds [Strata](https://github.com/Niko1221/Strata), an open-source (MIT) inference engine, for the **AMD Instinct MI210** (gfx90a) on **ROCm 10.2**, and the instructions to run the image: download the model, start the container, call the API.

The image serves an OpenAI- and Anthropic-compatible API for:

| Model | Status on the MI210 |
|---|---|
| **Qwen3.8-Flash-Next** (`UD-IQ3_XXS`, 262,144-token context, image input, MTP draft layer) | **Verified** on the GPU: 85 tok/s short, 74 to 79 tok/s at 242k tokens. See [Measured](#measured) |
| **Inkling-2-Mini** | **Experimental, not yet run.** The engine is built for the CPU only. See [Inkling-2-Mini](#inkling-2-mini) |

> **Unofficial.** Strata publishes no build for AMD Instinct cards, and neither Strata's maintainers nor AMD support this configuration. This project is not affiliated with Strata, AMD, Qwen or Thinking Machines. It builds Strata's **official source** at a pinned release: no forks, no prebuilt binaries.

## Requirements

- An AMD Instinct MI210 (64 GB). Other gfx90a cards (MI250, MI250X) should work but are untested.
- An x86-64 Linux host with the `amdgpu` kernel driver (`/dev/kfd` present). No ROCm install is needed on the host: the image carries ROCm 10.2.
- Docker.
- At least 64 GB of RAM for Qwen. Its 28.8 GB embedding table is kept in host RAM.
- About 120 GB of disk: the image is 33 GB and the Qwen files are 60 GB.

## 1. Build the image

```bash
git clone https://github.com/WiLine-Edge-Cloud/strata-rocm-mi210.git && cd strata-rocm-mi210
docker build -t strata-rocm-mi210:v0.2.33-rocm10.2.0 docker/
```

The build takes 30 to 60 minutes. It clones Strata at the pinned release, stops if the tag no longer points at the expected commit, and compiles the engine for gfx90a. [What the build changes](#what-the-build-changes) lists the fixes it applies.

| Build argument | Default | Meaning |
|---|---|---|
| `STRATA_TAG`, `STRATA_COMMIT` | `v0.2.33` and its commit | The Strata release. See [Upgrading Strata](#upgrading-strata) |
| `ROCM_VERSION` | `10.2.0` | The ROCm base image |
| `GPU_ARCH` | `gfx90a` | The GPU architecture to compile for |
| `INKLING` | `cpu` | `cpu` builds `strata-inkling` into the image, `off` leaves it out |
| `BUILD_JOBS` | `8` | Parallel compile jobs. Each takes up to about 2 GB of RAM |

## 2. Download the model

The model files are not in the image. Download them once into a folder on the host, here `models/`: the Qwen3.8-Flash-Next quant (four files, about 60 GB) and its vision encoder (0.9 GB).

```bash
mkdir -p models
docker run --rm -e HF_HUB_DISABLE_XET=1 -v "$PWD/models:/models" python:3.12-slim sh -ec '
  pip install --no-cache-dir -q huggingface_hub
  hf download unsloth/Qwen3.8-Flash-Next-GGUF --include "UD-IQ3_XXS/*" --local-dir /models
  hf download ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF mmproj-Qwen3.8-Flash-Next-BF16.gguf --local-dir /models/mmproj'
```

If the host already has the `hf` command, run the two `hf download` lines directly with `--local-dir models` and `--local-dir models/mmproj`. Add `-e HF_TOKEN=...` if Hugging Face asks you to log in.

The result:

```
models/UD-IQ3_XXS/Qwen3.8-Flash-Next-UD-IQ3_XXS-00001-of-00004.gguf   (and 00002 to 00004)
models/mmproj/mmproj-Qwen3.8-Flash-Next-BF16.gguf
```

`UD-IQ3_XXS` is the quant that fits one MI210 with the full 262,144-token context and every expert in GPU memory.

## 3. Start the container

Create an API key and a folder for the server's data, then start the server on the first MI210:

```bash
openssl rand -hex 32 > api-key && chmod 600 api-key
mkdir -p data

docker run -d --name strata \
  --device /dev/kfd --device /dev/dri/renderD128 \
  --ulimit memlock=-1 --init --restart unless-stopped \
  -v "$PWD/models:/models:ro" \
  -v "$PWD/data:/data" \
  -v "$PWD/api-key:/run/secrets/api_key:ro" \
  -p 127.0.0.1:8080:8080 \
  strata-rocm-mi210:v0.2.33-rocm10.2.0
```

| Option | Why |
|---|---|
| `--device /dev/kfd --device /dev/dri/renderD128` | The GPU. `ls -l /dev/dri/by-path/` shows which render node is which card |
| `--ulimit memlock=-1` | Lets the container keep the embedding table locked in RAM |
| `-v .../models:/models:ro` | The model files from step 2 |
| `-v .../data:/data` | Where the server keeps what it builds: the pack, the MTP draft layer, the engine log |
| `-v .../api-key:/run/secrets/api_key:ro` | The key clients must send. Create the file before the first start |
| `-p 127.0.0.1:8080:8080` | The API, on the host only. It is plain HTTP: put HTTPS and a firewall in front before you open it to a network |

The first start takes a few minutes. It builds a 1.4 GB pack in `data/` and reads the embedding table into RAM. Later starts take about 65 seconds. The port opens only once the model is loaded:

```bash
docker logs -f strata                                  # start-up messages
docker ps --filter name=strata                         # "healthy" when the model is loaded
curl http://127.0.0.1:8080/health
```

Then call it:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Authorization: Bearer $(cat api-key)" -H "Content-Type: application/json" \
  -d '{"model":"qwen3.8-Flash","messages":[{"role":"user","content":"Hello"}]}'
```

The endpoints are `/v1/chat/completions`, `/v1/messages` (Anthropic format), `/v1/models`, `/health` (no key needed), `/metrics` and `/metrics/prometheus`.

At this point the server runs without the MTP draft layer, at about 60 tok/s. Step 4 brings it to 85 tok/s.

## 4. Turn on the MTP draft layer

With the model's MTP (multi-token prediction) draft layer, Strata proposes several tokens per step and the model checks them. Strata builds this layer from the original checkpoint: it downloads only the 31 `mtp.*` tensors (about 6 GB) at a pinned revision and checks each against a SHA-256. Run this once, then restart the server:

```bash
docker run --rm -v "$PWD/data:/data" --entrypoint strata-prepare-mtp strata-rocm-mi210:v0.2.33-rocm10.2.0
docker restart strata          # docker logs strata now says "MTP draft layer: on"
```

It takes about five minutes on a fast connection and needs no GPU. The result is in `data/mtp/rt/`. The downloaded tensors in `data/mtp/src/` (6 GB) are read by this step only.

## Settings

Every setting has a default, so the command in step 3 needs none. Change one with `-e NAME=value`:

| Setting | Default | Meaning |
|---|---|---|
| `MODEL` | `qwen3.8-flash-next` | Or `inkling-2-mini` |
| `MODEL_QUANT` | `UD-IQ3_XXS` | The quant folder in `/models` |
| `CTX_SIZE` | `262144` | Context length in tokens |
| `MODEL_ALIAS` | `qwen3.8-Flash` | The model name clients send |
| `STRATA_KV` | `int8` | KV cache storage: `int8`, `fp16`, `q4_0`, `k8v4` |
| `STRATA_MTP` | `auto` | `auto` uses the MTP draft layer once it is prepared, `off` never |
| `STRATA_VISION` | `gpu` | Image input: `gpu` (about 1.4 GiB of GPU memory), `cpu` or `off` |
| `STRATA_REASONING_EFFORT` | `medium` | Thinking level for requests that name none: `none`, `low`, `medium`, `high`. A hint to the model |
| `STRATA_REASONING_BUDGET_TOKENS` | `8192` | The most tokens a reply may think before the server makes the model answer. The hard cap |
| `STRATA_CONVERSATION_CACHE_MIB` | `8192` | RAM for parked conversations: a waiting conversation is kept here while another request uses the GPU |
| `STRATA_LOCK_EMBEDDINGS` | `on` | Keep the embedding table locked in RAM while the server runs |
| `STRATA_NAME` | the render node | Name of the engine log in `data/logs/`, for example `renderD128.log` |
| `STRATA_EXTRA_ARGS` | | Extra engine options, space-separated |

[`docker/entrypoint.sh`](docker/entrypoint.sh) lists them all at its top and is the place to look for exactly what the engine is started with.

**A memory limit.** If you add `--memory`, keep it loose. Docker counts the model files' page cache (about 27 GiB) against the container, and Strata takes what is left as the RAM it may use.

**A second MI210.** Start a second container with the other render node and another port. Both share `models/` and `data/`: the pack and the MTP layer are built once, the embedding table is held in RAM once, and each server writes its own log. Give each its own CPU cores, because each server pins its threads to the first four cores it may use and two servers would otherwise share them. On a 32-core host, for example:

```bash
docker run -d --name strata-gpu2 --cpuset-cpus 16-31 \
  --device /dev/kfd --device /dev/dri/renderD129 \
  --ulimit memlock=-1 --init --restart unless-stopped \
  -v "$PWD/models:/models:ro" -v "$PWD/data:/data" -v "$PWD/api-key:/run/secrets/api_key:ro" \
  -p 127.0.0.1:8081:8080 \
  strata-rocm-mi210:v0.2.33-rocm10.2.0
```

Add `--cpuset-cpus 0-15` to the first container to match.

## Inkling-2-Mini

Strata runs Inkling-2-Mini on a separate engine, `strata-inkling`. Its GPU backends are NVIDIA CUDA and a **wave32** RDNA HIP backend, so neither runs on a wave64 Instinct card, and the gfx906 compatibility layer doesn't cover it yet. This image builds `strata-inkling` with its **CPU backend**: the model runs on the host's CPU cores, not on the MI210.

| | |
|---|---|
| Checked | The engine compiles from the pinned source, in the image build and in CI. It accepts the options the entrypoint passes |
| Not checked | Downloading the model file, loading it, and answering a request. Nobody has started this server with a model yet, so expect to debug it |
| Not set up | Image input for Inkling |

Running Inkling on the MI210's GPU needs a port of its kernels to wave64. [docs/VALIDATION.md](docs/VALIDATION.md) says why and lists the open checks.

```bash
# The model: Strata's SQ-20 pack, 19.4 GB, at the revision Strata v0.2.33 pins.
docker run --rm -e HF_HUB_DISABLE_XET=1 -v "$PWD/models:/models" python:3.12-slim sh -ec '
  pip install --no-cache-dir -q huggingface_hub
  hf download strata-engine/Inkling-2-Mini-Strata Inkling-2-Mini-SQv2-20.strata \
    --revision 5623ceb47d7a01db827460ce1c23e7818a75661b --local-dir /models/inkling'

docker run -d --name strata-inkling -e MODEL=inkling-2-mini \
  --init --restart unless-stopped \
  -v "$PWD/models:/models:ro" -v "$PWD/data:/data" -v "$PWD/api-key:/run/secrets/api_key:ro" \
  -p 127.0.0.1:8082:8080 \
  strata-rocm-mi210:v0.2.33-rocm10.2.0
```

## Day to day

```bash
docker logs -f strata                       # start-up messages
sudo tail -f data/logs/renderD128.log       # the engine log: every request with its speed in tok/s
docker restart strata                       # about 65 seconds
docker stop strata                          # stops the server and releases the RAM
```

The engine log is named after the GPU's render node. For a server that runs for months, add `--log-opt max-size=100m --log-opt max-file=5` to the `docker run` command so Docker's own log stays small.

## When something goes wrong

| What you see | Why | What to do |
|---|---|---|
| `curl` can't connect just after a start | The port opens only when the model is loaded | Wait until `docker ps` says `healthy` |
| `no API key in /run/secrets/api_key` | The key file didn't exist when the container was created, so Docker made a folder with that name | `docker rm -f strata`, remove the `api-key` folder, create the file (step 3), start again |
| `no model in /models/UD-IQ3_XXS` | The model folder is empty or mounted from the wrong place | Compare with the result shown in step 2 |
| `nothing is mounted at /data` | The `-v .../data:/data` option is missing, so the pack and the MTP layer are lost with the container | Add the option |
| `MTP draft layer: not prepared` | The draft layer hasn't been built, so the server runs at about 60 tok/s | Step 4 |
| `no vision encoder at ...: image input is off` | The vision encoder isn't in `models/mmproj/` | Run the second `hf download` of step 2 |
| `lock-embeddings: mlock failed` | The container may not lock memory, or the host is short of RAM. The server runs on, but Linux can drop the embedding table from RAM and generation then slows down | Add `--ulimit memlock=-1`, and check free RAM |
| `Requested CPUs are not available` | `--cpuset-cpus` names cores this machine doesn't have | Use cores it has: `nproc` |

## What the build changes

Strata documents one source build for wave64 AMD cards, the gfx906 (MI50/MI60) "compatibility layer". The MI210 is also a wave64 card. This image runs that same build with the MI210's architecture named instead (`-DSTRATA_HIP_GFX906=ON -DCMAKE_HIP_ARCHITECTURES=gfx90a`).

At v0.2.33 that build path doesn't compile as published. Upstream says of it that it "is checked to compile and nothing more". These are the changes the Dockerfile makes, all small and in [`docker/`](docker/):

| Change | Why |
|---|---|
| [`hip_compat_extra.h`](docker/hip_compat_extra.h): six CUDA runtime names mapped to their HIP equivalents | They're missing from the compat header. Each mapping is guarded, so it does nothing once upstream adds the name |
| `-include strata_hip.h` for HIP sources | Some sources use CUDA names before they include the header that maps them |
| [`patches/0001`](docker/patches/0001-gemm-guard-hipblaslt-call.patch) | A hipBLASLt call is compiled even where hipBLASLt isn't linked |
| [`patches/0002`](docker/patches/0002-gfx906-deferred-gdn-is-cuda-only.patch) | "Deferred GDN" (opt-in, off by default) is CUDA-only. It's refused on gfx906 the way upstream refuses it on its other non-CUDA backends |

None of this has been proposed upstream yet. It should be.

## Upgrading Strata

v0.2.33 is the only release this repository has been built at. Upstream doesn't test this build path, so a new release can bring new compile errors.

1. Find the commit behind the new tag: `git ls-remote https://github.com/Niko1221/Strata.git 'refs/tags/v0.2.34^{}'`.
2. Build under a new image name, so the old image stays for a rollback:
   ```bash
   docker build -t strata-rocm-mi210:v0.2.34-rocm10.2.0 \
     --build-arg STRATA_TAG=v0.2.34 --build-arg STRATA_COMMIT=<that commit> docker/
   ```
3. If a patch no longer applies, the build stops and names it. Check whether upstream has fixed that problem, and drop the patch if it has.
4. Start a container from the new image and test it before you remove the old one.

Each release builds its own pack at its first start (`data/packs/UD-IQ3_XXS-v0.2.33`), which adds about a minute. The MTP layer isn't rebuilt by itself. To rebuild it with the new release's tools, delete `data/mtp/rt` and `data/mtp/mtp-*.gguf`, then run step 4 again.

## Measured

Measured on one MI210 on 2026-12-16 with this build (Strata v0.2.33, ROCm 10.2.0): `UD-IQ3_XXS`, a 262,144-token context, int8 KV, the GPU picture reader on, and the engine options the image uses by default. The v0.2.16 column was measured on identical hardware with the same model files, without the MTP layer. The engine log reports the speed of every request, so you can compare your own numbers.

| | v0.2.33 + MTP (this image) | v0.2.16, no MTP |
|---|---|---|
| Generation, short prompt | 85 to 88 tok/s | 58 to 63 tok/s |
| Generation, 12 mixed requests (chat, code, long-form writing, summary) | 91.9 tok/s | 61.4 tok/s |
| Generation with 103k tokens in context | 82.5 tok/s | 56.5 tok/s |
| Generation with 242k tokens in context | 74 to 79 tok/s | 52.6 tok/s |
| Prompt reading at 103k / 242k | 1,333 / 1,101 tok/s | 1,209 / 981 tok/s |
| MTP drafts accepted | 60 to 70% | n/a |
| GPU memory in use, every expert resident | 59,617 of 65,520 MiB | 58,530 of 65,520 MiB |
| Start-up once the pack exists (the first start builds it: under 3 minutes) | about 65 s | about 90 s |

At temperature 0 the answer was the same text with and without MTP. A test picture with known shapes, colours and text was described correctly. There were no GPU driver errors.

For comparison, llama.cpp `b12555` built for ROCm 10.2.0, on the same card and model files and with its own MTP draft head, ran at 52 tok/s with short prompts and 25 to 27 tok/s at 242k tokens.

[docs/VALIDATION.md](docs/VALIDATION.md) records how each claim on this page was checked, and which parts have not run on an MI210 yet.

## Repository layout

```
docker/                    everything that goes into the image
  Dockerfile               builds Strata for gfx90a: Qwen engine, picture readers, strata-inkling (CPU)
  hip_compat_extra.h       the six CUDA names the build path is missing
  patches/                 the two source patches
  entrypoint.sh            starts the server; every setting and its default is listed at its top
  prepare-mtp.sh           builds the MTP draft layer (strata-prepare-mtp in the image)
  lock-embeddings.py       keeps the embedding table in RAM (strata-lock-embeddings in the image)
docs/VALIDATION.md         what has and has not been verified
.github/workflows/ci.yml   lint, and the parts of the build that need no GPU
```

## License

This repository is under the MIT license (see [LICENSE](LICENSE)). Strata is MIT. The model weights come under their own licenses from their publishers, and you download them yourself. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
