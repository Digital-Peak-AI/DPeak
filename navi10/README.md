# Mistral 5 Nano 95B-A7B on an RX 5600 XT 6 GB (Navi 10 / RDNA1)

Linux + AMD HIP port of `antchonk`'s `ncx` engine for RDNA1 (`gfx1010`), running both [Contour C2-Lite](https://huggingface.co/nivhypyr/Contour-C2-Lite-NemoChonk-Nano-95B-A7B-GGUF) and [ISTA-DASLab GSQ-RCO](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF) GGUF files at up to **256K context in Q8_0 KV** on a 6 GB card with 32 GB of RAM.

**Which file?** With 6 GB of VRAM and 32 GB of RAM, a ~28 GB file (`Contour-C2-Lite` or `GSQ-RCO-IQ2_XXS`). The trunk (2.69 GiB) and ~1,250–1,300 hot experts (~2.0 GiB) stay in VRAM; the remaining experts stay in pinned + pageable host RAM (0 SSD reads during decode).

Measured on 26 December 2026: RX 5600 XT 6 GB (`gfx1010`), Ryzen 7 5700X (8C/16T Zen 3), 31 GiB DDR4, Fedora Linux 45 (kernel `7.3.11-300.fc45.x86_64`, GNOME desktop active, ~0.8 GiB VRAM held by compositor), ROCm `7.14.0a20260612`, 28 GB `mistral-5-nano-95b-a7b-mtp.gguf` (`--ctx 262144 --kv q8_0 --tmax 512 --vram-reserve-mib 192`).

Through the server with [`rtx/bench.py`](../rtx/bench.py) (`--spec 1 --dmtp5 gguf`):

| Prompt | Tokens read | First word | Reading | Writing |
|---|---:|---:|---:|---:|
| short question | 37 | 0.3 s | — | **50.3 tok/s** (1,200 tokens) |
| 4,000-token prompt | 4,321 | 15.1 s | **286 tok/s** | **55.0 tok/s** (256 tokens) |
| 18,000-token prompt | 18,294 | 55.6 s | **329 tok/s** | **52.5 tok/s** (256 tokens) |

Direct engine A/B on the same binary with [`amd/prompts.json`](../amd/prompts.json) (raw single-token decode, no drafter):

| Same PC, same file, same binary | Generic HIP fallback (`NCX_RDNA1_PKF16_GEMM=0 NCX_HIP_RDNA1_FP16=0`) | RDNA1 kernels (`=1`, default on `gfx101x`) | Speedup |
|---|---:|---:|---:|
| Read 4,096 tokens | 127.2 tok/s (32.19 s) | **328.2 tok/s** (12.48 s) | **2.58×** |
| Read 18,000 tokens | 126.4 tok/s (142.44 s) | **320.4 tok/s** (56.17 s) | **2.53×** |
| Write 128 tokens (no drafter, 29 `hipGraph`s) | 47.50 tok/s (2.69 s) | **47.38 tok/s** (2.70 s) | 1.00× |

*Note: running headless without a desktop compositor frees ~1 GiB of extra VRAM for additional hot expert slots and wider prefill super-batches.*

## 1. Build

Linux, ROCm (`hip-dev`, `hipblas-dev`, and ROCm `clang++` — system `/opt/rocm` or a Strata TheRock `.venv`), CMake 3.24+, Ninja. Downloads nothing, installs nothing.

```sh
navi10/build.sh
```

This configures `engine/src/nemochonk/hip` with `-DNCX_HIP_C2=ON -DNC_HIP_ARCH=gfx1010` (leaving the default `NCX_HIP_C2=OFF` `amd/build.sh` path untouched) and builds `build-navi10/strata-nemochonk`, `nc_unit_test`, and `nc_vmm_probe`.

## 2. Check

```sh
build-navi10/nc_vmm_probe
build-navi10/nc_unit_test
```

## 3. Use it

```sh
navi10/start.sh /path/to/mistral-5-nano-95b-a7b-mtp.gguf
```

The chat page is <http://127.0.0.1:8093> and the OpenAI-compatible API is `http://127.0.0.1:8093/v1` (model `nemochonk-nano-95b-a7b`). To benchmark through the server:

```sh
python3 rtx/bench.py --url http://127.0.0.1:8093 --model nemochonk-nano-95b-a7b --sizes 4096,18000 --write 256
```

## 4. Turn parts off

| Variable | Effect |
|---|---|
| `NCX_RDNA1_PKF16_GEMM=0` | Disables the custom RDNA1 `v_pk_fma_f16` prefill GEMM (`ncx_oldtc.cuh`) and falls back to `hipBLAS` |
| `NCX_HIP_RDNA1_FP16=0` | Disables the RDNA1 packed FP16 grouped MoE prefill (`ncx_hip_iq.cuh`) |
| `NCX_ELASTIC_KV=0` | Disables HIP VMM elastic KV + elastic expert pool (`ncx_kvarena.hpp`) |
| `NCX_CPU_PIN=0`, `NCX_CPU_REST=0` | Disables Linux sysfs physical-core pinning and Zen `monitorx`/`mwaitx` rest (`ncx_cpu_expert.cpp`) |

## What changed

All changes are opt-in (`-DNCX_HIP_C2=ON` in `engine/src/nemochonk/hip/CMakeLists.txt`) or strictly guarded under `#if defined(STRATA_USE_HIP)` / `ArchClass::RDNA1`, leaving `rtx/` (Windows CUDA) and `amd/` (`ncx_amd` RX 7900 XTX) untouched.

- **C2-Lite + GSQ-RCO on HIP** (`ncx_c2_trunk.cu`, `ncx_c2_experts.cu`, `ncx_c2_step.{hpp,cu,inc}`, `ncx_c2_dsa_pp.cu`, `ncx_dmtp.inc`, `ncx_pack.{hpp,cpp}`): portable HIP loads/lanes, coherent mapped doorbells (`hipHostMallocCoherent`), Q8_0 KV inside the 29 decode `hipGraph`s, and a Wave32 LDS-tiled DSA indexer scorer (`launch_dsa_select`).
- **RDNA1 (`gfx101x`) packed FP16 prefill** (`ncx_oldtc.cuh`, `ncx_hip_iq.cuh`, `ncx_main.cu`): native `v_pk_fma_f16` GEMM (`128x64` / `64x64` / `32x64` / `16x64`), direct split-GDP output into `d_gdp_fused` with compact scratch (`r1_f16_compact`), and packed FP16 grouped MoE prefill (`k_expert_iq_w1/w2_r1_hip`).
- **RDNA1 Wave32 & ISA primitives** (`hip_compat/intrinsics.hpp`, `hip_compat/dp4a_rdna1.hpp`, `ncx_hip_dpp.cuh`, `ncx_gdp_prefill.cuh`): `v_sad_u8` fast path for `dp4a(0x01010101, ...)` and Wave32 DPP shuffles.
- **Linux KFD VMM & host tuning** (`ncx_kvarena.hpp`, `ncx_main.cu`, `ncx_cpu_expert.cpp`): HIP VMM elastic KV + elastic pool (`hipMemAddressReserve` / `hipMemMap`), AMDGPU sysfs whole-card VRAM accounting, Linux sysfs physical-core pinning, and Zen `monitorx`/`mwaitx`.

License: MIT, like Strata. Based on [Strata](https://github.com/Niko1221/Strata) by Niko1221 and contributors. Not affiliated with Strata, AMD, Mistral, ISTA-DASLab or nivhypyr.
