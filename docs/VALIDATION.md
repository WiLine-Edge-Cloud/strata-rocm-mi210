# Validation

This file lists what has to be shown on real MI210 hardware before each claim in the README holds, and records the results. Each check has a status: **pending**, **pass** or **fail**, with a date.

## Build (Strata v0.2.33, ROCm 10.2.0, gfx90a)

| # | Check | How | Status |
|---|---|---|---|
| B1 | The tag still points at the pinned commit, and the HIP aliases are present | `docker compose build` (the Dockerfile checks both) | pending |
| B2 | The gfx906-compat engine configures and compiles for gfx90a with Inkling off | as above, `strata` and `strata-device` built | pending |
| B3 | Both picture readers build (`strata-vision`, `strata-vision-hip`) | as above | pending |
| B4 | `strata-inkling` builds with no GPU backend | as above with `INKLING=cpu` | pending |
| B5 | `INKLING=off` builds and leaves `strata-inkling` out | `docker build --build-arg INKLING=off ...` | pending |
| B6 | `strata-device --list-devices` sees the MI210 in the container | `docker compose run --rm --entrypoint strata-device qwen --list-devices` | pending |

## Qwen3.8-Flash-Next

| # | Check | How | Status |
|---|---|---|---|
| Q1 | Loads `UD-IQ3_XXS` with the 262,144 context, every expert in GPU memory | `docker compose up -d`, then the engine log and `mem_info_vram_used` | pending |
| Q2 | Smoke test answers | `scripts/smoke-test.sh` | pending |
| Q3 | MTP draft layer prepares | `strata-prepare-mtp`, files in `data/mtp/rt/` | pending |
| Q4 | Starts with `--mtp`, and reports draft acceptance and speed | the engine log after a restart | pending |
| Q5 | Generation speed at 10k / 30k / 100k / 242k, with and without MTP | benchmark (to be added under `bench/`) | pending |
| Q6 | Same prompt at temperature 0, with and without MTP: same answer | two requests | pending |
| Q7 | Image input with the GPU reader | a test picture with known content | pending |
| Q8 | No GPU driver errors during load and benchmark | `dmesg` | pending |

## Inkling-2-Mini

| # | Check | How | Status |
|---|---|---|---|
| I1 | The SQ-20 pack downloads at the pinned revision | `DOWNLOAD=inkling` | pending |
| I2 | The entrypoint's engine options are right for the CPU backend | `strata-inkling --help`, then the start log | pending |
| I3 | Answers through the API | `scripts/smoke-test.sh` | pending |
| I4 | GPU feasibility: does the CUDA backend compile through the gfx906 compat layer? | an exploratory build on the server | pending |

### Why Inkling has no GPU path yet

As of Strata v0.2.33:

- `engine/src/inkling2/hip/` is a separate HIP backend for **wave32** RDNA cards (gfx10/11/12). Its reductions are hard-coded for 32 lanes (`wave32_sum`, `wave32_max`), so it would give wrong results on a 64-lane card.
- `engine/src/inkling2/cuda/` (about 55,000 lines) is the NVIDIA backend. Under `STRATA_HIP_GFX906` its CMake calls `enable_language(CUDA)` and `find_package(CUDAToolkit)`, which fails in a ROCm-only image. It also contains PTX inline assembly and Blackwell-only paths, which would have to be left out or replaced.
- Strata's documentation doesn't mention CDNA or Instinct for Inkling.

There are two possible routes:

1. Compile the CUDA backend through the gfx906 compat layer, as the main engine is compiled. This needs CMake changes and stand-ins for the PTX paths.
2. Make the RDNA HIP backend wave-size aware.

Either one should be proposed upstream rather than kept here as a patch.

## Results log

Add one line per run: the date, the host's GPU and ROCm, the image tag, the check numbers and the outcome.
