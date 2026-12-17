# Validation

This file says how each claim in the README was checked: on real MI210 hardware, without a GPU, or not yet. Each check has a status (**pass**, **partial** or **pending**) and a date.

## How the GPU checks were run

On 2026-12-16 the image was built and run on a machine with two MI210. The containers were started from a compose file that gave each one the devices, mounts and settings that the `docker run` command in the README gives. The engine options were the ones the entrypoint produces today when no setting is given; N2 below checks that.

Two things in the README have not yet run on an MI210 in this exact form:

- **The `docker run` command itself.** The same options have, through compose.
- **The embedding lock started inside the server container.** On the MI210 the same program ran in a container of its own. N3 and N6 test the new form without a GPU.

## Build (Strata v0.2.33, ROCm 10.2.0, gfx90a)

| # | Check | How | Status |
|---|---|---|---|
| B1 | The tag still points at the pinned commit, and the extra aliases and patches apply | the image build | pass 2026-12-16 |
| B2 | The gfx906-compat engine configures and compiles for gfx90a | the image build: `strata` and `strata-device` | pass 2026-12-16 |
| B3 | Both picture readers build (`strata-vision`, `strata-vision-hip`) | the image build | pass 2026-12-16 |
| B4 | `strata-inkling` builds with no GPU backend | the image build with `INKLING=cpu` | pass 2026-12-16 |
| B5 | `INKLING=off` builds and leaves `strata-inkling` out | `docker build --build-arg INKLING=off ...` | partial 2026-12-17: `INKLING=off` selects the empty stage and compiles nothing for Inkling (checked without ROCm, as in B7). The whole image has not been built this way |
| B6 | `strata-device --list-devices` sees the MI210 in the container | `strata-device --list-devices` in a container given `/dev/kfd` and the card's render node | pass 2026-12-16 ("AMD Instinct MI210, 64.0 GiB") |
| B7 | The parts that need no ROCm build on a plain Ubuntu base: the pinned source with the aliases and patches, and `strata-inkling` (CPU) | `docker build --target source --build-arg ROCM_IMAGE=ubuntu:24.04 docker/`, then the same with `--target inkling-cpu`. CI runs both on every push | pass 2026-12-17 (Ubuntu 24.04, arm64) |

The image's last step now also copies `strata-lock-embeddings` into it. The whole image has not been rebuilt since that one-line change.

## Qwen3.8-Flash-Next on the MI210

| # | Check | How | Status |
|---|---|---|---|
| Q1 | Loads `UD-IQ3_XXS` with the 262,144 context, every expert in GPU memory | start the server, then the engine log and `mem_info_vram_used` | pass 2026-12-16 (58,289 MiB without MTP, 59,617 with) |
| Q2 | Answers a streamed chat request | one request to `/v1/chat/completions` | pass 2026-12-16 (60.4 tok/s without MTP) |
| Q3 | MTP draft layer prepares | `strata-prepare-mtp`, files in `data/mtp/rt/` | pass 2026-12-16 (about 5 minutes) |
| Q4 | Starts with `--mtp`, and reports draft acceptance and speed | the engine log after a restart | pass 2026-12-16 (draft layer 1,100 MiB; 57 of 90 drafts accepted) |
| Q5 | Generation speed at 10k / 30k / 100k / 242k, with and without MTP | streamed requests of known length; the engine log reports the speed of each | partial 2026-12-16: with MTP 85-88 short, 82.5 at 103k, 74-79 at 242k tok/s; without MTP 60.4 short; 10k/30k not run |
| Q6 | Same prompt at temperature 0, with and without MTP: same answer | two requests | pass 2026-12-16 |
| Q7 | Image input with the GPU reader | a test picture with known content | pass 2026-12-16 (shapes, colours and text correct) |
| Q8 | No GPU driver errors during load and benchmark | `dmesg` | pass 2026-12-16 |
| Q9 | Two servers at once, one per GPU, each pinned to its own cores | two containers, then both engine logs | pass 2026-12-16 (cores 0-15 and 16-31; 59,627 MiB of GPU memory in use on each card) |
| Q10 | The API beyond plain chat: a request without the key is refused, thinking, tool calling, the Anthropic `/v1/messages` format, `/metrics/prometheus` | one request of each kind to each server | pass 2026-12-16, on both servers |
| Q11 | The model download commands of the README | README, step 2 | pending. The files used above were already on the machine |
| Q12 | The README's `docker run` command and the in-container embedding lock, on an MI210 | README, step 3, then `grep Mlocked /proc/meminfo` (about 26.8 GiB) | pending |

## Inkling-2-Mini

| # | Check | How | Status |
|---|---|---|---|
| I1 | The SQ-20 pack downloads at the pinned revision | README, "Inkling-2-Mini" | pending |
| I2 | The entrypoint's engine options are right for the CPU backend | `strata-inkling --help`, then the start log | partial 2026-12-17: the engine built from the pinned source (B7) accepts `--model`, `--max-context`, `--cpu` and `--serve`, and stops at the missing model file. It has not been started with a model |
| I3 | Answers through the API | one request to `/v1/chat/completions` | pending |
| I4 | GPU feasibility: does the CUDA backend compile through the gfx906 compat layer? | an exploratory build | pending |

### Why Inkling has no GPU path yet

As of Strata v0.2.33:

- `engine/src/inkling2/hip/` is a separate HIP backend for **wave32** RDNA cards (gfx10/11/12). Its reductions are hard-coded for 32 lanes (`wave32_sum`, `wave32_max`), so it would give wrong results on a 64-lane card.
- `engine/src/inkling2/cuda/` (about 55,000 lines) is the NVIDIA backend. Under `STRATA_HIP_GFX906` its CMake calls `enable_language(CUDA)` and `find_package(CUDAToolkit)`, which fails in a ROCm-only image. It also contains PTX inline assembly and Blackwell-only paths, which would have to be left out or replaced.
- Strata's documentation doesn't mention CDNA or Instinct for Inkling.

There are two possible routes:

1. Compile the CUDA backend through the gfx906 compat layer, as the main engine is compiled. This needs CMake changes and stand-ins for the PTX paths.
2. Make the RDNA HIP backend wave-size aware.

Either one should be proposed upstream rather than kept here as a patch.

## Without a GPU

Run on 2026-12-17 on Ubuntu 24.04 (arm64, Docker 29) in a test image: the real entrypoint, MTP script and embedding lock, in the folder layout of the real image, with stand-ins for the engine, the pack builder and the API server, and four small GGUF files under the real names. The `docker run` command was the README's, with stand-in device files.

| # | Check | Status |
|---|---|---|
| N1 | The README's `docker run` command with no setting: the model is found, the pack is built in `data/packs/UD-IQ3_XXS-v0.2.33`, the container turns healthy, `/health` answers on the published port | pass |
| N2 | With no setting, the entrypoint gives the engine the same options and server configuration as the compose service used on the MI210. Only the name of the log differs | pass |
| N3 | The embedding lock inside the server container locks the whole table with `--ulimit memlock=-1`. Without that option it says so and the server keeps running. `STRATA_LOCK_EMBEDDINGS=off` turns it off | pass |
| N4 | Clear messages, and no start, for a missing or empty API key file and for a missing model. A warning when nothing is mounted at `/data` | pass |
| N5 | Settings are passed on: context size, thinking effort, an empty thinking budget, the log name | pass |
| N6 | Two containers started together on one data folder: the pack is built once, each writes its own log (`renderD128.log`, `renderD129.log`), each sees only its own cores, and the table is locked in RAM once, not twice | pass |
| N7 | `MODEL=inkling-2-mini` with no GPU device: the entrypoint picks `strata-inkling` and its options | pass (the engine itself was not started) |

## Results log

One line per run: the date, the hardware, the image, the checks and the outcome.

- 2026-12-16, MI210, ROCm 10.2.0 image, Strata v0.2.33. First build: the gfx906 path stopped in `qsa.cu` (`__forceinline__` and `uint8_t` not declared: a CUDA header was used before the HIP runtime was included). After a forced include of the compat header: six CUDA names missing from the compat header, an unguarded hipBLASLt call in `gemm.cu`, then a link error for the CUDA-only deferred GDN wrappers. All fixed in `docker/` (see README, "What the build changes"). `strata-inkling` (CPU) built at the first attempt.
- 2026-12-16, MI210, image `strata-rocm-mi210:v0.2.33-rocm10.2.0`. Full image build passed (B1-B4, B6). Qwen on one GPU: Q1-Q4 and Q6-Q8 pass; Q5 partly (see table). MTP gave +42% at short prompts and +46% at 103k tokens over v0.2.16 without MTP.
- 2026-12-16, two MI210 in one machine, same image. Both servers running at once (Q9) and the API checks on each (Q10). Twelve streamed requests (chat, code, long-form writing, summary) against each GPU while the other still ran v0.2.16 without MTP: 91.9 against 61.4 tok/s overall.
- 2026-12-17, no GPU (Ubuntu 24.04 on arm64, Docker 29). The Dockerfile's `source` and `inkling-cpu` stages built with `ROCM_IMAGE=ubuntu:24.04` (B7): the tag still points at the pinned commit and both patches apply. `INKLING=off` stage selection (B5, in part). `strata-inkling` option parsing (I2, in part). The start-up path in a test image (N1-N7).
