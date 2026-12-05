# Changelog

One line per release. Commits are on `main`; tags `p104-v11` to `p104-v22x` point at them (`p104-v22x` = `d76195c`, tree-identical to production build `34d41a5`). Numbers and receipts are in [BENCHMARKS.md](BENCHMARKS.md) and [`audit/`](../../audit/). See also the open [change timeline PR #1](https://github.com/average-user-887/llamascal/pull/1).

| Release | Commit | What changed |
|---|---|---|
| **[`p104-v22x`](https://github.com/average-user-887/llamascal/releases/tag/p104-v22x)** | `d76195c` | Zero-shared-memory `GATED_DELTA_NET` for `n_tokens == 1`; Pascal `Q4_0` `n=1` MMVQ k-loop; `Q5_K n=2` paired 8-byte loads; faster transposed `concat`, `ssm_conv`, `cpy` index math and contiguous `F32` binary ops; tiny-M quantized `MUL_MAT` routed to cuBLAS. A `Q8_0` MMVQ k-loop (`6f10124`) was reverted because it broke `-ub 1` KLD parity. MTP serving +2.02% vs `v21`. ([PR #2](https://github.com/average-user-887/llamascal/pull/2)) |
| `p104-v21` | `cf2e602` | `n>=1` `float4` GatedDeltaNet, lifted FlashAttention `gqa_limit`, hoisted MoE MMVQ, `n=4` `Q4_K`/`Q5_K` k-loop, paired `LDG.64` `q8_1` loads for `Q4_K n=2` and `Q5_K n=3`. |
| `p104-v19` | `d3492bc` | Paired 8-byte `q8_1` loads in the `Q4_K` 3-column MMVQ (-18% to -31% operator latency; +7.5% MTP serving). |
| [`p104-v17`](https://github.com/average-user-887/llamascal/releases/tag/p104-v17) | `f60e8ba` | Shared-memory staged `float4` GatedDeltaNet (`n>=16`), `half2` FlashAttention decode (`ncols<=8`), fused `gate+up` `n=1` MMVQ, wide MoE MMVQ, single-warp `small_k` `n=1` k-loops. Rejected and reverted in the same cycle: packed-nibble `Q4_K` MMQ, chunked GatedDeltaNet, unconditional `half2` KV (slowed prefill 23%). |
| [`p104-v16`](https://github.com/average-user-887/llamascal/releases/tag/p104-v16) | `636e68f` | MMQ tail-wave `J=64` guard, thin `F32` `MMVF` router fast path, `Q4_K J<=16` `i0`-outer loop. |
| `p104-v15b` | `c01d483` | `Q5_K` `i0`-outer MMQ, `DKQ=256` `nbatch_fa=64` FlashAttention, hoisted `n=1` MMVQ k-loops, fix for the `v14` `small_k` regression on sub-2B models. |
| [`p104-v22x`](https://github.com/average-user-887/llamascal/releases/tag/p104-v22x), [`p104-v14`](https://github.com/average-user-887/llamascal/releases/tag/p104-v14) | `585eb84` | Column-outer `Q4_K` 3-column MMVQ, `I=64, J=128` Pascal `dp4a` MMQ tiles, `__ldg` plus single `expf` in the KDA GatedDeltaNet path. |
| `p104-v13` | `67df1fa` | Magic-float `dp4a` MMQ inner loops, `Q5_K`/`Q6_K` multi-column MMVQ, `P104_MTP_DRAFT_VOCAB` reduced MTP draft head. |
| `p104-v11` | `b098f6f` | First Pascal MMVQ parameter table: wide `vdr=8` `Q4_K`/`Q5_K` and `vdr=4` `Q6_K` decode kernels. |

Releases with attached binaries and checksums (the `p104-v22x` release also ships `llamascal-audit-receipts-v22x.tar.gz`, `v22x-from-v21.patch` and `v22x-p104-bundle.patch`; `p104-v21` is a tag only, so the previous binary release is `p104-v17`): [`p104-v14`](https://github.com/average-user-887/llamascal/releases/tag/p104-v14), [`p104-v16`](https://github.com/average-user-887/llamascal/releases/tag/p104-v16), [`p104-v17`](https://github.com/average-user-887/llamascal/releases/tag/p104-v17) and the [latest release](https://github.com/average-user-887/llamascal/releases/latest).
