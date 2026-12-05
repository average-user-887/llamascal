# Validation gates

A change is merged or promoted only if it passes every gate below, on every card where it applies. Gates are checked against the previous release as control, never against a remembered number. Receipts for each gate live under [`audit/`](../../audit/) and in the release notes.

| Gate | What is run | Pass criterion |
|---|---|---|
| **Provenance** | `ldd`-style witness that each benchmarked binary resolves every project shared library from the package under test; SHA-256 of `libggml-cuda` and each binary | All binaries pass; hashes recorded in the release |
| **G1 Correctness** | `test-backend-ops` on the touched ops (for example `MUL_MAT`, `MUL_MAT_ID`, `MUL_MAT_FUSION`, `FLASH_ATTN_EXT`, `GATED_DELTA_NET`) on each card | Zero failures |
| **G2 Speed** | Warmed `llama-bench` and serving runs in ABBA order (control, candidate, candidate, control), several repeats, serving configuration | Candidate beats control with both candidate legs above both control legs; start-to-end drift reported and small |
| **G3 Quality (KLD)** | `llama-perplexity --kl-divergence` on WikiText-2 (`5 x 1024` tokens), candidate against control logits, at `-ub 1`, `3` and `512` | Mean KLD at most `0.0007` and same-top-p at least `98.5%`; bit-exact (`0.000000`) where the change should not alter arithmetic |
| **G4 Parity** | Same benchmark in the container build and the host build, order C H H C, no-mmap or discarded warm-up | Difference below 1% |
| **VRAM margin** | Peak VRAM at the serving configuration on the 8 GiB card | Fits with headroom (`Qwen3.5-9B` MTP, `-c 49152`: about 7.4 GiB) |
| **Thermal** | Serialized runs (one GPU active, CPU idle), cool-down before each leg, P104-100 power cap held at 140 W | No thermal trips; start and max temperatures recorded |
| **Transfer** | The same change re-checked on P104-100, Quadro P2000 and Quadro P620, one card at a time | No regression on any card |

## Rules of the road

- **Receipts first.** A pull request states the control commit, the candidate commit, the exact command and the numbers before it describes the idea. See [PR #2](https://github.com/average-user-887/llamascal/pull/2) for the format.
- **Negative results are kept.** Reverted or rejected experiments are logged with the receipt that killed them (see [CHANGELOG.md](CHANGELOG.md), `p104-v22x`).
- **Drift is reported.** ABBA start-to-end drift is printed next to every delta; deltas inside the drift are called neutral.
- **No cross-card ranking.** Results are per card and per model; the three cards are not compared with each other.
- **Upstream is not touched.** This fork is never pushed to or opened against `ggml-org/llama.cpp`.

## Example: a gate catching a regression

During `p104-v22x`, a faster `Q8_0` MMVQ kernel (`6f10124`) passed correctness and speed but failed G3: `Qwen3.5-9B` mean KLD at `-ub 1` was `0.001153` against the `0.0007` limit. Bisection pinned the commit; it was reverted in `34d41a5`, restoring bit-exact `-ub 1` KLD (`-0.000000`, `100.000%` same-top-p).
