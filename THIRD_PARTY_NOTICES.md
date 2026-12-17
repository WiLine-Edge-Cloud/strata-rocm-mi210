# Third-party software and models

This repository holds a Dockerfile and the scripts it copies into the image. The image contains, or its instructions download, the following:

| Component | Where it comes from | License |
|---|---|---|
| Strata (engine, server, tools) | github.com/Niko1221/Strata, tag pinned in `docker/Dockerfile`. Its license is copied to `/opt/strata/LICENSE` in the image | MIT |
| ROCm 10.2 base image | `docker.io/rocm/dev-ubuntu-24.04` | AMD's ROCm licenses (various open-source licenses) |
| Python packages | `terminal/requirements.txt` of Strata, from PyPI | per package |
| Download container (README, step 2) | `python:3.12-slim` from Docker Hub, with `huggingface_hub` from PyPI | Python: PSF license. The image's Debian packages: their own licenses. `huggingface_hub`: Apache-2.0 |
| Qwen3.8-Flash-Next GGUF | `unsloth/Qwen3.8-Flash-Next-GGUF` (Hugging Face) | see the model card |
| Qwen3.8-Flash-Next vision encoder | `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF` | see the model card |
| Qwen3.8-Flash-Next MTP tensors | `Qwen/Qwen3.8-Flash-Next`, fetched by Strata's `mtp_fetch.py` at a pinned revision | see the model card |
| Inkling-2-Mini Strata packs | `strata-engine/Inkling-2-Mini-Strata` at a pinned revision | see the model card |

Model weights are not distributed with this repository or the image. You download them yourself and must follow their licenses.

Product names (AMD, Instinct, ROCm, Qwen, Inkling, Strata) belong to their owners and are used here only to describe compatibility.
