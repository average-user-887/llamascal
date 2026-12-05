# Benchmarks

Every number here comes from a receipt: the release notes, [`audit/docs/LEDGER.md`](../../audit/docs/LEDGER.md) and the per-run files under [`audit/receipts/`](../../audit/receipts/). The `p104-v22x` rows are from the [`p104-v22x` release notes](https://github.com/average-user-887/llamascal/releases/tag/p104-v22x), whose raw receipts are in `llamascal-audit-receipts-v22x.tar.gz`, and [PR #2](https://github.com/average-user-887/llamascal/pull/2). Measured on the three certified cards (P104-100, Quadro P2000, Quadro P620), one card active at a time.

## Method

- **ABBA ordering.** Control (A) and candidate (B) run as A1 B1 B2 A2 (serving: 8 legs, A1 B1 B2 A2 A3 B3 B4 A4). The gain is the mean of B against the mean of A; start-to-end drift (`|A1-A4|/A1`) is reported and deltas inside it are treated as noise.
- **Warm-up.** In-process warm-up before timed repeats; cold mmap prefill ramps up and otherwise skews the first legs. Container-vs-host parity runs use no-mmap (`-lm none`) or a discarded warm-up.
- **Serialized and thermal-guarded.** One GPU active, CPU otherwise idle, cool-down to a fixed temperature before each leg, abort at a trip temperature; P104-100 held at its 140 W cap. Max temperatures are recorded with each run.
- **Serving metric.** Mean request `n_predicted / wall_seconds` over chat, code, agent and copy workloads on `llama-server` (`-c 49152 -fa on -ctk f16 -ctv f16 -ub 512 -bs --spec-type draft-mtp --spec-draft-n-max 2`, `P104_MTP_DRAFT_VOCAB=65536`), `Qwen3.5-9B-MTP-Q4_K_M`. `np=2` is the same with two slots.
- **Kernel metric.** `llama-bench -fa 1 -ub 512` (`pp512`, `tg128`, optionally at depth 4096 or 16384) and `test-backend-ops perf` for single operators.
- **Control is always the previous release**, rebuilt or packaged side by side, never a remembered number.

## Serving, P104-100 8 GiB (`Qwen3.5-9B-MTP-Q4_K_M`, `Q4_K_M`)

| Release | Commit | MTP `np=1` tok/s | `np=2` tok/s | 16.6K prefill tok/s | Decode after 16.6K tok/s | Peak VRAM |
|---|---|---:|---:|---:|---:|---:|
| `p104-v11` | `b098f6f` | 38.09 | 26.60 | 393.15 | 48.68 | 7369 MiB |
| `p104-v13` | `67df1fa` | 44.31 | 29.68 | 417.80 | 58.64 | 7365 / 7467 MiB |
| `p104-v17` | `f60e8ba` | 44.62 | 29.98 | 446.10 | 58.86 | 7365 / 7467 MiB |
| `p104-v19` | `d3492bc` | 47.95 | 31.37 | 446.40 | 64.53 | 7365 / 7467 MiB |
| `p104-v21` | `cf2e602` | 49.04 | 31.79 | 456-457 | 68.8-69.2 | 7365 / 7467 MiB |
| **`p104-v22x`** | `d76195c` | **49.96** | **32.10** | 459.1 | 69.35 | 7365 / 7467 MiB |

Peak VRAM is `np=1 / np=2`. Matched ABBA between neighbouring releases:

| Comparison | Control | Candidate | Gain | Drift |
|---|---:|---:|---:|---|
| `v19` vs `v21` (8 legs) | 48.12 | 49.04 | +1.92% | see receipt |
| **`v21` vs `v22x` (8 legs)** | 48.97 | 49.96 | **+2.02%** | A 0.800%, B 0.014% |
| `v21` vs `v22x`, `np=2` | 31.51 | 32.10 | +1.90% | - |

The 16.6K-prompt row for `v22x` is a single request per leg (prefill +0.37%, decode +0.65% vs `v21`). Draft acceptance is unchanged between `v21` and `v22x` (`0.782`), and KLD at `-ub 1` and `-ub 3` is bit-exact.

## Plain `llama-bench` on P104-100, `Qwen3.5-9B-Q4_K_M`

| Metric | Stock `5bacb7c` | `v11` | `v14` | `v17` | `v21` | `v21` vs stock |
|---|---:|---:|---:|---:|---:|---:|
| `pp512` tok/s | 532.90 | 535.98 | 620.68 | 635.38 | 633.77 | +18.9% |
| `tg128` tok/s | 29.63 | 38.93 | 39.06 | 38.92 | 39.24 | +32.4% |

`v22x` vs `v21`, same card and model, warmed ABBA, `maxT` 47-56 C: `tg128` +1.16% (depth 0) and +1.13% (depth 4096); `pp2` +4.32% and +8.61%; `pp3` +2.71% and +1.95%; `pp512` +0.72% and +0.42%.

## Release-to-release deltas

| Transition | Headline result (control to candidate) | Source |
|---|---|---|
| `v13` to `v14` | P104-100 `Qwen3.5-9B` `pp512` `584.11` to `620.68` (+6.26%); P2000 `Qwen3-8B` `pp512` `282.91` to `302.43` (+6.90%) | `p104-v14` release notes |
| `v15b` to `v16` | P104-100 `OLMoE-1B-7B` `pp128` `1529.92` to `1638.81` (+7.12%); P2000 `granite-3.1-1b` `pp8` +1.96%; `Qwen3.5-9B` neutral | `p104-v16` release notes |
| `v16` to `v17` | P620 `granite-3.1-1b` `tg128` `85.24` to `114.36` (+34.16%); P620 `Qwen3.5-0.8B` `tg128` `51.43` to `68.21` (+32.61%); P2000 `granite-3.1-1b` `tg128` `170.86` to `198.99` (+16.46%); P104-100 `OLMoE-1B-7B` `tg128` `178.57` to `186.93` (+4.68%) | `p104-v17` release notes |
| `v17` to `v19` | `Q4_K` 3-column MMVQ latency -18% to -31% on all three cards; MTP serving +7.5% | audit ledger |
| `v19` to `v21` | MTP serving +1.92%, `np=2` +1.51%, decode after 16.6K prompt +6.5%; operator-level `Q4_K n=2`, `Q5_K n=3` up to +32% | audit ledger |
| `v21` to `v22x` | MTP serving +2.02%, `np=2` +1.90%; small-batch decode and prefill +1% to +4% on `Qwen3.5-9B` | PR #2, audit ledger |

Neutral and negative results are shown where they occurred (for example `v15b` to `v16` `tg128` -0.38% on `OLMoE-1B-7B`, `v17` `tg128` -0.17% on `Qwen3.5-9B`). Some releases carried a regression that the next release fixed: `p104-v14` slowed sub-2B models through a `small_k` MMVQ path, fixed in `p104-v15b`.

## Reproduce

```bash
./test-backend-ops test -b CUDA0 -o MUL_MAT,MUL_MAT_ID,MUL_MAT_FUSION,FLASH_ATTN_EXT,GATED_DELTA_NET
./llama-bench -m model-Q4_K_M.gguf -ngl 99 -fa 1 -ctk f16 -ctv f16 -ub 512 -p 512 -n 128 -r 5
```

Run control and candidate binaries in A B B A order on a cooled card, and report both legs. The *Pascal benchmark report* issue template asks for exactly this.
