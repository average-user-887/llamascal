# llamascal

**Pascal (`sm_61`) CUDA kernel work for `llama.cpp`, validated on three real cards.** A fork of [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) that replaces generic CUDA fallback paths with kernels tuned for NVIDIA GP10x GPUs (no Tensor Cores, 1/64-rate FP16, `__dp4a` INT8 dot products). Output quality is the first constraint: every change is gated on correctness and KL-divergence parity before speed is even looked at.

| | |
|---|---|
| **Supported GPUs** | Pascal `sm_61` with `__dp4a`. Benchmarked and certified: **P104-100** (8 GiB, 140 W cap), **Quadro P2000** (5 GiB), **Quadro P620** (2 GiB). Other GTX 10-series / Quadro / Tesla Pascal cards should work but are not measured (list below). |
| **Current production release** | **`p104-v22x`** (tag `p104-v22x` = `d76195c`, tree-identical to the production build `34d41a5`; in service since 2026-12-04). Get it from the [latest release](https://github.com/average-user-887/llamascal/releases/latest). |
| **Headline gain, `p104-v22x` vs `p104-v21`** | **+2.02%** end-to-end serving tok/s (`Qwen3.5-9B` MTP, `np=1`, 8-leg ABBA, `48.97` to `49.96` tok/s) and **+1.90%** at `np=2`, with bit-exact KLD at `-ub 1` and `-ub 3`. |
| **Cumulative, `p104-v21` vs stock upstream** | P104-100 `Qwen3.5-9B` plain decode `29.63` to `39.24` tok/s (**+32.4%**), prefill `pp512` `532.9` to `633.8` tok/s (**+18.9%**). MTP serving `38.09` to `49.04` tok/s from `p104-v11` to `p104-v21`. |

Gains are small per release on purpose: later releases keep only changes that survive the gates, and reverted experiments are logged ([example: the `v22x` revert of a faster but KLD-breaking `Q8_0` kernel](docs/llamascal/CHANGELOG.md)). All numbers above come from receipts under [`audit/`](audit/) and the release notes; none are projections.

### Quick start

```bash
# 1. download the Linux tarball and SHA256SUMS.txt from the latest release page
#    https://github.com/average-user-887/llamascal/releases/latest
sha256sum -c SHA256SUMS.txt --ignore-missing         # 2. verify
mkdir llamascal && tar xzf llamascal-p104-*-linux-x86_64-cuda-sm61.tar.gz -C llamascal   # 3. unpack
cd llamascal && LD_LIBRARY_PATH=. ./llama-server -m model-Q4_K_M.gguf -ngl 99 -fa on -ub 512   # 4. run
```

Details, build-from-source and MTP speculative serving: [`docs/llamascal/INSTALL.md`](docs/llamascal/INSTALL.md).

### Documentation

| Doc | What it covers |
|---|---|
| [`docs/llamascal/INSTALL.md`](docs/llamascal/INSTALL.md) | Prebuilt tarball, checksum verification, build from source, serving configs |
| [`docs/llamascal/BENCHMARKS.md`](docs/llamascal/BENCHMARKS.md) | Measurement method and release-by-release results |
| [`docs/llamascal/CHANGELOG.md`](docs/llamascal/CHANGELOG.md) | `p104-v11` to `p104-v22x`, one line per release |
| [`docs/llamascal/VALIDATION.md`](docs/llamascal/VALIDATION.md) | The gates a change must pass to be merged or promoted |
| [`audit/`](audit/) | Sanitized receipts, patch series, hashes, ledger |

### How changes are validated

1. **Correctness:** `test-backend-ops` on every card, zero failures.
2. **Quality:** WikiText-2 KL divergence against the previous release at several `-ub` values (mean KLD at most `0.0007`, same-top-p at least `98.5%`).
3. **Speed:** warmed, interleaved ABBA runs on the serving configuration, with drift reported.
4. **Parity:** container build vs host build within 1%.
5. **Headroom:** VRAM margin checked, runs thermally guarded at the 140 W cap.
6. **Transfer:** the change is re-checked on P104-100, P2000 and P620, one card at a time.

Full definitions in [`docs/llamascal/VALIDATION.md`](docs/llamascal/VALIDATION.md). Results from your own Pascal card are welcome: use the *Pascal benchmark report* issue template.

### Links

[Releases](https://github.com/average-user-887/llamascal/releases) | [Merged PR #2, `v22b` optimizations](https://github.com/average-user-887/llamascal/pull/2) | [Open PR #1, change timeline and receipt-first workflow](https://github.com/average-user-887/llamascal/pull/1) | [Upstream project](https://github.com/ggml-org/llama.cpp)

> The sections below are the detailed fork reference. Per-release numbers for `p104-v22x` are in [`docs/llamascal/BENCHMARKS.md`](docs/llamascal/BENCHMARKS.md); the kernel-level tables below were measured up to `p104-v21`.

---


Pascal (`sm_61` / GP10x) CUDA kernels and `llama.cpp` runtime for K-quantized dense, hybrid GatedDeltaNet, and Mixture-of-Experts (MoE) LLM inference, forked from [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) (`upstream-base` `5bacb7c`).

Bring your own compatible GGUF model.

---

## Why `llamascal`?

NVIDIA Pascal GP10x GPUs (`sm_61`) remain widely available with 2–24 GiB of GDDR5/GDDR5X VRAM and native `__dp4a` 4-way INT8 dot-product hardware (`GGML_CUDA_CC_DP4A`), yet differ sharply from Turing/Ampere+ and `sm_60`:

- **No Tensor Cores** and **1/64-rate scalar FP16** (`!FAST_FP16_AVAILABLE`), making naive `half` arithmetic and `F2F` conversions severe bottlenecks.
- **Quarter-rate integer-to-float (`I2F`)** and costly integer `XMAD` scale multiplications inside standard `dp4a` K-quant loops.
- **48 KiB shared memory per block** and **255 registers per thread**, where multi-column decode (`n = 2..4` for speculative/MTP verify and multi-slot batching) easily hits `LDG.32` load-issue or occupancy cliffs.

`llamascal` replaces generic fallback paths with Pascal-tuned `MMVQ`, `MMQ`, `FlashAttention`, `GatedDeltaNet`, and `MMVF` kernels across **11 modified source files (`+1,844 / -152` lines)** while preserving WikiText-2 KLD parity and passing `test-backend-ops` across three GP10x dies.

---

## Latest Release: [`p104-v22x`](https://github.com/average-user-887/llamascal/releases/tag/p104-v22x) (`d76195c`)

Built on `p104-v21` (`cf2e602`), merged in [PR #2](https://github.com/average-user-887/llamascal/pull/2); the `p104-v22x` tag is tree-identical to `34d41a5`, the commit the production build came from.

- **GatedDeltaNet decode**: zero-shared-memory `gated_delta_net_pascal_f4_n1` fast path for `n_tokens == 1`.
- **MMVQ**: Pascal `vdr=4` hoisted-`y` `Q4_0` `n=1` k-loop, `Q5_K n=2` paired 8-byte `q8_1` loads.
- **Other ops**: transposed-`src1` `CONCAT`, coalesced `SSM_CONV` prefill plus `float4` `n_t=1` path, 32-bit `fast_div_modulo` in `cpy_scalar`, contiguous 1D `float4` path for binary `F32` ops, tiny-M (`<=32`) quantized `MUL_MAT` at batch `>=64` routed to cuBLAS.
- **Reverted by the gates**: a `Q8_0` MMVQ k-loop (`6f10124`) broke `Qwen3.5-9B` `-ub 1` KLD parity (`0.002049`) and a `Q6_K` `n=2..3` k-loop failed its op gate; both were dropped.
- **Measured vs `p104-v21`** (P104-100, `Qwen3.5-9B` MTP serving, 8-leg ABBA): `48.97` to `49.96` tok/s (**+2.02%**), `np=2` `31.51` to `32.10` (**+1.90%**), KLD bit-exact at `-ub 1` and `-ub 3`, VRAM margin 642 MiB. Cumulative MTP serving vs `p104-v17` is about +11.8% (chained from three separate ABBAs).

The `p104-v21` release (below) was the previous production build; it has a tag but no binary release.

### `p104-v21` (`cf2e602`) highlights

- **Paired 8-byte (`LDG.64`) `q8_1` multi-column MMVQ (`v19`–`v21`)**: Replaces scattered `LDG.32` activation reads with aligned 9x `LDG.64` block-pair loads for `Q4_K` (`n=2`, `n=3`) and register-cached `Q5_K` (`n=3`), cutting `Q4_K n=3` operator latency by **18–31%** and accelerating `Q4_K n=2` / `Q5_K n=3` by **9–32%** across P104-100, Quadro P2000, and Quadro P620.
- **Pascal `MMVQ` K-quant decode (`v11`–`v21`)**: Dedicated `MMVQ_PARAMETERS_PASCAL` dispatch with `vdr=8` (`2x LDG.128`) wide `Q4_K`/`Q5_K` vec-dots, `vdr=4` funnel-shift `Q6_K` vec-dots, hoisted `q8_1` + magic-float across fused `gate+up` FFN projections, single-warp `small_k` (`K < 2048`) `n=1` k-loops, `n=4` `Q4_K`/`Q5_K` k-loops (`K >= 4096`), and multi-token MoE `mul_mat_vec_q_moe` wide vec-dots.
- **Pascal `dp4a` `MMQ` prefill (`v13`–`v16`)**: Rewritten `Q4_K`/`Q5_K`/`Q6_K` inner loops using IEEE-754 `0x4B000000` magic-float conversion and hoisted `f32` scales (`I=64, J=128` tiles + SM-aware tail-wave `J=64` guard + `i0`-outer register-saving loops).
- **Pascal `FlashAttention` & `GatedDeltaNet` (`v14`–`v21`)**: `half2 KV_tmp` for `ncols <= 8` in `fattn-tile.cuh` (halving SMEM on decode without `ncols > 8` prefill `F2F` penalties), `DKQ=256` `nbatch_fa=64`, lifted Pascal `gqa_limit`, and shared-memory staged `float4` `gated_delta_net_pascal_f4` (`T_TILE=8`, `n_tokens >= 1`).
- **MTP Speculative Serving (`v13`–`v21`)**: Optional `P104_MTP_DRAFT_VOCAB=N` reduced draft LM-head prefix projection when backend sampling (`-bs`) is enabled, reaching **49.04 tok/s** mean single-stream wall throughput (`68.8–69.2 tok/s` decode after a 16.6K prompt) on `Qwen3.5-9B-MTP-Q4_K_M` within 8 GiB VRAM on P104-100.

See the [GitHub Releases](https://github.com/average-user-887/llamascal/releases) page for release notes, patch bundles, and pre-built Linux x86-64 binaries.

---

## Supported GPUs

`llamascal` targets **NVIDIA Pascal `sm_61`** (`GP102`, `GP104`, `GP106`, `GP107`, `GP108`) GPUs with hardware `__dp4a` support:

| Tier / Family | Verified & Compatible `sm_61` GPUs |
|---|---|
| **Directly Benchmarked & Certified** | **NVIDIA P104-100** (`GP104`, 20 SMs, 8 GiB GDDR5X, 140 W cap), **Quadro P2000** (`GP106`, 8 SMs, 5 GiB GDDR5, 75 W cap), **Quadro P620** (`GP107`, 4 SMs, 2 GiB GDDR5) |
| **GeForce GTX 10-Series (`sm_61`)** | GTX 1080 Ti, TITAN Xp, TITAN X (Pascal), GTX 1080, GTX 1070 Ti, GTX 1070, GTX 1060 (6 GB / 3 GB), GTX 1050 Ti, GTX 1050, GT 1030 |
| **Quadro Pascal (`sm_61`)** | Quadro P6000 (24 GB), P5000 (16 GB), P4000 (8 GB), P2200 (5 GB), P2000 (5 GB), P1000 (4 GB), P620, P600, P400 |
| **Tesla & Compute Pascal (`sm_61`)** | Tesla P40 (24 GB), Tesla P6 (16 GB), Tesla P4 (8 GB), P102-100 (10 GB), P104-100 (8 GB), P106-100 (6 GB), P106-090 (3 GB) |

> **Note on `sm_60` (`GP100`) and `sm_62` (`GP10B`)**: Tesla P100 and Quadro GP100 use `sm_60` (`GP100`), which provides 2x-rate FP16 instead of `__dp4a` INT8 dot-product instructions (`sm_62` Jetson TX2 also lacks `__dp4a`). `llamascal`'s `dp4a` MMVQ and MMQ kernels require **`sm_61`** (`-DCMAKE_CUDA_ARCHITECTURES=61-real`).

---

## Verified Performance

All benchmarks were executed serialized (single active GPU, thermal guard active, zero thermal trips) using ABBA interleaved ordering against `upstream-base` (`5bacb7c`) and prior release tags.

### 1. P104-100 (`GP104` 8 GiB, 140 W) — MTP Speculative Serving (`Qwen3.5-9B-MTP-Q4_K_M`)

Measured via `llama-server` (`-c 49152 -fa on -ctk f16 -ctv f16 -ub 512 --spec-type draft-mtp --spec-draft-n-max 2`, 8-arm ABBA across chat/code/agent/copy workloads; metric = mean request `n_pred / wall_s`):

| Release (`Commit`) | Serving Config Notes | 8-Arm `np=1` MTP (tok/s) | 2-Slot `np=2` (tok/s) | 16.6K Prefill `pp` (tok/s) | 16.6K Decode `tg` (tok/s) | Peak VRAM (`np=1 / np=2`) |
|---|---|---:|---:|---:|---:|---:|
| `p104-v11` (`b098f6f`) | Initial Pascal MMVQ, pre-`-bs` / full draft vocab | 38.09 | 26.60 | 393.15 | 48.68 | 7369 MiB / — |
| `p104-v13` (`67df1fa`) | + `-bs`, `P104_MTP_DRAFT_VOCAB=65536`, `c7a` MMQ, `k4` | 44.31 | 29.68 | 417.80 | 58.64 | 7365 / 7467 MiB |
| `p104-v17` (`f60e8ba`) | + `float4` GDN (`n>=16`), `half2` FA decode, `small_k` | 44.62 | 29.98 | 446.10 | 58.86 | 7365 / 7467 MiB |
| `p104-v19` (`d3492bc`) | + Paired `LDG.64` `q8_1` in `Q4_K n=3` MMVQ (`+7.5%` vs `v17`) | 47.95 | 31.37 | 446.40 | 64.53 | 7365 / 7467 MiB |
| **`p104-v21` (`cf2e602`)** | + `n>=1` `float4` GDN, FA `gqa_limit`, `Q4_K n=2` & `Q5_K n=3` `LDG.64` | **49.04** *(+28.7% vs v11)* | **31.79** *(+19.5% vs v11)* | **456–457** *(+16.1% vs v11)* | **68.8–69.2** *(+41.7% vs v11)* | **7365 / 7467 MiB** |

*(In `c17-g2` matched 8-leg ABBA against `p104-v19` control `48.12 tok/s`, `p104-v21` delivered `+1.92%` single-stream MTP, `+1.51%` `np=2`, `+2.1%` 16.6K prefill, and `+6.5%` decode after 16.6K context.)*

### 2. Cross-Card `llama-bench` Progression (`Stock 5bacb7c` → `v11` → `v14` → `v17` → `v19` → `v21`)

Standalone kernel throughput (`-fa 1`, F16 KV cache, no speculative decoding):

| GPU | Model (`Q4_K_M`) | Metric | Stock (`5bacb7c`) | `p104-v11` | `p104-v14` | `p104-v17` | `p104-v19` | `p104-v21` | Net Gain vs Stock |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **P104-100** | `Qwen3.5-9B` | `pp512@d0` | 532.90 | 535.98 | 620.68 | 635.38 | 633.86 | 633.77 | **+18.9%** *(+2.0% @d4k vs v19)* |
| **P104-100** | `Qwen3.5-9B` | `tg128@d0` | 29.63 | 38.93 | 39.06 | 38.92 | 39.00 | **39.24** | **+32.4%** |
| **P104-100** | `Qwen3.5-9B` | `tg128@d16384` | 27.10 | — | 34.82 | **35.76** | — | — | **+32.0%** |
| **P104-100** | `OLMoE-1B-7B` | `tg128` / `pp512` | 140.32 / 2298 | — | 170.71 / 2503 | **186.93 / 2506** | — | — | **+33.2% / +9.1%** |
| **P104-100** | `Qwen3-8B` | `tg128@d0` | 33.87 | **44.92** | — | — | — | — | **+32.6%** |
| **Quadro P2000** | `Qwen3-8B` (`-ngl 33`) | `pp512@d0` | 257.95 | 258.13 | **302.43** | — | — | — | **+17.2%** *(tg128 `-ngl 99`: **+34.4%**)* |
| **Quadro P2000** | `Qwen3.5-0.8B` | `tg` / `pp128` | 103.80 / 1897 | — | 89.60\* / 2249 | **120.17 / 2525** | +0.07% vs v17 | **+1.28% tg / +2.70% pp@d4k** vs v19 | **+17.3% tg / +33.1% pp128** |
| **Quadro P2000** | `granite-3.1-1b` | `tg` | 172.73 | — | 139.91\* | **198.99** | +0.00% vs v17 | **+1.00% tg / +2.88% pp@d4k** vs v19 | **+16.4% tg** |
| **Quadro P620** | `Qwen3.5-0.8B` | `tg` / `pp128` | 49.06 / 943 | — | 41.98\* / — | **68.21 / 1134** | +0.02% vs v17 | **+1.74% tg / +3.08% pp@d4k** vs v19 | **+41.4% tg / +20.3% pp128** |
| **Quadro P620** | `granite-3.1-1b` | `tg` | 85.78 | — | 65.22\* | **114.36** | -0.01% vs v17 | **+0.65% tg / +3.77% pp@d4k** vs v19 | **+34.2% tg** |

*\*Note: `p104-v14` exhibited a `small_k` (`K < 2048`) MMVQ lane-utilization regression on sub-2B models; this was fixed in `p104-v15b` (`c01d483`, recovering `104.17` / `171.57` tok/s on P2000 and `51.39` / `85.23` tok/s on P620) and accelerated in `p104-v17` (`f60e8ba`) via single-warp `small_k` k-loops.*

### 3. Multi-Column `MMVQ` Operator Gains (`p104-v17` → `p104-v19` → `p104-v21`)

Multi-column `MMVQ` (`n = 2, 3`) directly governs MTP draft verification (`n = 3` for `draft-n-max 2`) and 2-slot server decoding (`n = 2`). Measured via `test-backend-ops perf` (`m = 4096..12288, k = 4096`):

| Operator Kernel | Transition | P104-100 (`GP104`) | Quadro P2000 (`GP106`) | Quadro P620 (`GP107`) |
|---|---|---|---|---|
| `Q4_K` (`ncols_dst = 3`) | `v17` → `v19` (`d3492bc`) | **-20.1% to -23.6%** latency (`162.4 → 125.0 us` at `12288x4096`) | **-18.3% to -19.0%** latency | **-29.8% to -30.8%** latency |
| `Q4_K` (`ncols_dst = 2`) | `v19` → `v21` (`cf2e602`) | **-8.7% to -19.6%** latency (`145.1 → 116.7 us` at `4096x12288`) | **+10.3% to +10.7%** speed | **+22.2% to +23.0%** speed |
| `Q5_K` (`ncols_dst = 3`) | `v19` → `v21` (`cf2e602`) | **-18.6% to -23.4%** latency (`208.2 → 159.4 us` at `4096x12288`) | **+26.0% to +26.8%** speed | **+31.3% to +31.8%** speed |

---

## Summary of Modified Files (`upstream-base..p104-v21`; `p104-v22x` adds the ops listed above, see [PR #2](https://github.com/average-user-887/llamascal/pull/2))

`git diff --stat upstream-base..p104-v21` touches **11 files (`+1,844` insertions, `-152` deletions)**:

| File | Diff (`+ / -`) | Summary of Pascal (`sm_61`) Changes |
|---|---:|---|
| `ggml/src/ggml-cuda/mmvq.cu` | `+1,170 / -65` | `MMVQ_PARAMETERS_PASCAL` table; wide `vdr=8` `Q4_K`/`Q5_K` & `vdr=4` funnel-shift `Q6_K` vec-dots; hoisted `gate+up` `n=1` k-loops; single-warp `small_k` (`K < 2048`) `n=1` k-loops; `n=4` `q45` k-loop; wide MoE `mul_mat_vec_q_moe`; paired `LDG.64` `q8_1` loads for `Q4_K n=2,3` and `Q5_K n=3`. |
| `ggml/src/ggml-cuda/gated_delta_net.cu` | `+179 / -9` | SMEM-staged `float4` `gated_delta_net_pascal_f4` kernel (`T_TILE=8`, `n_tokens >= 1`) eliminating per-column `expf()` and global `q/k` reloads; `__ldg` loads and single `expf` in KDA path. |
| `ggml/src/ggml-cuda/mmq-vec-dot.cuh` | `+173 / -32` | Pascal `dp4a` MMQ `Q4_K`/`Q5_K`/`Q6_K` inner loops using `0x4B000000` magic-float conversion and hoisted `f32` scales; `Q5_K` and `Q4_K J<=16` `i0`-outer loops to prevent register spills. |
| `ggml/src/ggml-cuda/fattn-tile.cuh` | `+116 / -44` | `half2 KV_tmp` for `ncols <= 8` on `!FAST_FP16_AVAILABLE` (`-16%..-39%` decode latency, `0%` prefill penalty); `DKQ=256` `nbatch_fa=64` (`ncols=4,8`); lifted Pascal `gqa_limit` cap. |
| `ggml/src/ggml-cuda/ggml-cuda.cu` | `+71 / -0` | Opt-in (`GGML_P104_OPPROF_BUILD`) per-operator CUDA event attribution profiler. |
| `ggml/src/ggml-cuda/mmq.cuh` | `+42 / -2` | Float `ds` scale layout in `block_q8_1_mmq` shared-memory tiles and Pascal `dp4a` tile hooks. |
| `src/models/qwen35.cpp` | `+32 / -0` | `P104_MTP_DRAFT_VOCAB=N` reduced vocabulary prefix slice on the MTP draft LM head when backend sampling (`-bs`) is active. |
| `ggml/src/ggml-cuda/mmq.cu` | `+28 / -0` | Pascal (`sm_61`) tail-wave `J=64` tile selector guard when `nsm < nblocks_128 < 2 * nsm`. |
| `tests/test-backend-ops.cpp` | `+24 / -0` | Production decode (`4096..12288`, `248320`) and `small_k` (`1024x1024`, `2048x2048`, `n=1..3`) `MUL_MAT` perf shapes. |
| `ggml/src/ggml-cuda/mmq-config-pascal-dp4a.cuh` | `+6 / -0` | `I=64, J=128` Pascal `dp4a` MMQ tile configurations for `Q4_K`, `Q5_K`, and `Q6_K`. |
| `ggml/src/ggml-cuda/mmvf.cu` | `+3 / -0` | Pre-Turing thin `FP32` `MMVF` fast path (`nrows <= 128`) for small-batch MoE router projections. |

---

## Quickstart: Build & Serve

### Build from Source (`sm_61`)

Requires a Linux/Windows CUDA toolkit supporting `sm_61` (tested with CUDA 12.x; note CUDA 13.0+ drops Maxwell/Pascal offline compilation, so use CUDA 12.x such as CUDA 12.8/12.9) and CMake 3.18+:

```bash
git clone https://github.com/average-user-887/llamascal.git
cd llamascal

cmake -B build \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=61-real \
  -DCMAKE_BUILD_TYPE=Release

cmake --build build -j"$(nproc)" --target llama-cli llama-server llama-bench llama-perplexity test-backend-ops
```

### Standard OpenAI-Compatible Serving (2–24 GiB Pascal)

```bash
./build/bin/llama-server \
  -m /path/to/model-Q4_K_M.gguf \
  -ngl 99 -fa on -ctk f16 -ctv f16 -ub 512 \
  --cache-ram 1024 --host 127.0.0.1 --port 8080
```

### High-Throughput MTP Speculative Serving (8 GiB+ Pascal, `Qwen3.5-MTP`)

For GGUF models bundling a Multi-Token Prediction (`nextn`) head (such as `Qwen3.5-9B-MTP-Q4_K_M.gguf`), enable backend sampling (`-bs`), 2-token MTP drafting, and the 64K draft-vocab prefix:

```bash
P104_MTP_DRAFT_VOCAB=65536 ./build/bin/llama-server \
  -m /path/to/Qwen3.5-9B-MTP-Q4_K_M.gguf \
  -ngl 99 -c 49152 -np 1 -fa on -ctk f16 -ctv f16 -ub 512 -bs \
  --spec-type draft-mtp --spec-draft-n-max 2 \
  --cache-ram 1024 --host 127.0.0.1 --port 8080
```

---

## Verification & Audit Trail

Run operator correctness and benchmark checks directly on your Pascal GPU:

```bash
# Verify CUDA kernels against CPU reference
./build/bin/test-backend-ops test -b CUDA0 -o MUL_MAT,MUL_MAT_ID,MUL_MAT_FUSION,FLASH_ATTN_EXT,GATED_DELTA_NET

# Standalone prefill + decode benchmark
./build/bin/llama-bench -m /path/to/model-Q4_K_M.gguf -ngl 99 -fa 1 -ctk f16 -ctv f16 -ub 512 -p 512 -n 128
```

Sanitized benchmark receipts, exported patch series, binary SHA-256 records, thermal guard scripts, and chronological engineering ledgers are archived in [`audit/`](https://github.com/average-user-887/llamascal/tree/main/audit):

- [`audit/README.md`](https://github.com/average-user-887/llamascal/blob/main/audit/README.md) — Audit bundle overview and reproduction guide
- [`audit/docs/LEDGER.md`](https://github.com/average-user-887/llamascal/blob/main/audit/docs/LEDGER.md) & [`audit/docs/CARDS-SUMMARY.md`](https://github.com/average-user-887/llamascal/blob/main/audit/docs/CARDS-SUMMARY.md) — Chronological ABBA, KLD, and multi-card transfer records
- Verify manifest integrity:
  ```bash
  cd audit && sha256sum -c MANIFEST.sha256
  ```

---

## Repository Branches & Tags

### Branches

- `main` — Default branch tracking the latest promoted `llamascal` source (`p104-v22x`, `d76195c`), this `README.md`, and the [`audit/`](https://github.com/average-user-887/llamascal/tree/main/audit) verification archive.
- `llamascal` — Pure code branch (`cf2e602`) atop `upstream-base` without `audit/`, for clean `git diff upstream-base..llamascal` inspection or rebasing.
- `upstream-base` — Unmodified `ggml-org/llama.cpp` baseline (`5bacb7c`).

### Release Tags (`p104-v11` .. `p104-v22x`)

| Tag | Commit | Highlights |
|---|---|---|
| [`p104-v22x`](https://github.com/average-user-887/llamascal/releases/tag/p104-v22x) | `d76195c` | **Latest**: zero-SMEM GDN `n_tokens == 1`, `Q4_0` `n=1` and `Q5_K n=2` MMVQ, faster `CONCAT`/`SSM_CONV`/`CPY`/binary ops, tiny-M cuBLAS routing (+2.02% MTP serving vs `p104-v21`). |
| [`p104-v21`](https://github.com/average-user-887/llamascal/releases/tag/p104-v21) | `cf2e602` | `n>=1` `float4` GDN, lifted Pascal `fattn-tile` `gqa_limit`, hoisted MoE MMVQ, `n=4` `q45` k-loop, and paired `LDG.64` `q8_1` loads for `Q4_K n=2` & `Q5_K n=3`. |
| [`p104-v19`](https://github.com/average-user-887/llamascal/releases/tag/p104-v19) | `d3492bc` | Paired 8-byte (`LDG.64`) `q8_1` loads in Pascal `Q4_K` 3-column MMVQ (`-18%..-31%` op latency across 3 GPUs; `+7.5%` MTP serving). |
| [`p104-v17`](https://github.com/average-user-887/llamascal/releases/tag/p104-v17) | `f60e8ba` | SMEM-staged `float4` GDN (`n>=16`), `half2 KV_tmp` decode FlashAttention (`ncols<=8`), fused `gate+up` `n=1` MMVQ, wide MoE MMVQ, and single-warp `small_k` `n=1` k-loops. |
| [`p104-v16`](https://github.com/average-user-887/llamascal/releases/tag/p104-v16) | `636e68f` | Pascal MMQ tail-wave `J=64` guard, thin `FP32` `MMVF` MoE router fast-path, and `Q4_K J<=16` `i0`-outer loop. |
| `p104-v15b` | `c01d483` | `Q5_K` `i0`-outer MMQ, `DKQ=256` `nbatch_fa=64` FlashAttention, hoisted `n=1` MMVQ k-loops, and `small_k` (`K < 2048`) MMVQ fix. |
| [`p104-v14`](https://github.com/average-user-887/llamascal/releases/tag/p104-v14) | `585eb84` | Column-outer `Q4_K n=3` MMVQ, `I=64, J=128` Pascal `dp4a` MMQ tiles, and KDA `__ldg` + single-`expf` GDN. |
| `p104-v13` | `67df1fa` | Magic-float `dp4a` MMQ inner loops (`c7a`), `Q5_K`/`Q6_K` multi-column MMVQ (`k4`), and `P104_MTP_DRAFT_VOCAB` (`c2`). |
| `p104-v11` | `b098f6f` | Initial Pascal `MMVQ_PARAMETERS_PASCAL` wide `vdr=8` `Q4_K`/`Q5_K` and `vdr=4` `Q6_K` decode kernels (`k1`/`k3`). |

---

## License

MIT License — see [`LICENSE`](LICENSE). Based on [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) (MIT).
