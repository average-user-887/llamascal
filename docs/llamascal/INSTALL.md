# Install

llamascal targets NVIDIA Pascal `sm_61` GPUs (GTX 10-series, Quadro P-series, Tesla P4/P40, P102/P104/P106-100). Pascal `sm_60` (P100) and `sm_62` (Jetson TX2) lack `__dp4a` and are not targeted. You bring your own GGUF model.

## Option 1: prebuilt tarball (Linux x86-64)

Releases that ship binaries attach `llamascal-p104-<tag>-linux-x86_64-cuda-sm61.tar.gz` and a `SHA256SUMS.txt`. The current production release is [`p104-v22x`](https://github.com/average-user-887/llamascal/releases/tag/p104-v22x) (tag `d76195c`); its assets are `llamascal-p104-v22x-linux-x86_64-cuda-sm61.tar.gz`, `SHA256SUMS.txt`, `llamascal-audit-receipts-v22x.tar.gz` (raw receipts, analysis scripts), `v22x-from-v21.patch` and `v22x-p104-bundle.patch`. The v22x host build uses CUDA 12.0 and needs glibc 2.38+ (for example Ubuntu 24.04) and an AVX-512 CPU; on other CPUs build from source.

```bash
# or: gh release download p104-v22x -R average-user-887/llamascal -p 'llamascal-p104-v22x-linux-x86_64-cuda-sm61.tar.gz' -p SHA256SUMS.txt
sha256sum -c SHA256SUMS.txt --ignore-missing
mkdir llamascal && tar xzf llamascal-p104-*-linux-x86_64-cuda-sm61.tar.gz -C llamascal
cd llamascal
LD_LIBRARY_PATH=. ./llama-server -m /path/to/model-Q4_K_M.gguf -ngl 99 -fa on -ub 512 --host 127.0.0.1 --port 8080
```

`LD_LIBRARY_PATH=.` is optional for `p104-v22x` (binaries carry `RUNPATH=$ORIGIN`) and required for older tarballs. After unpacking, `sha256sum -c HASHES.txt` verifies every shipped file. Note: to keep build paths out of the binaries, they were replaced with equal-length placeholders before packaging (no code bytes changed); the hashes of the original audited build are in `HASHES-audited.txt` inside the tarball and match [PR #2](https://github.com/average-user-887/llamascal/pull/2).

The tarball is flat: `llama-server`, `llama-bench`, `llama-perplexity`, `test-backend-ops` plus the `libggml*`, `libllama*` shared objects. It needs an NVIDIA driver with CUDA 12 support and the CUDA 12 runtime libraries (`libcudart`, `libcublas`). Check `sha256sum` of `libggml-cuda.so.1.0.0` against the release notes or `audit/` if you want to confirm the exact build.

Sanity check on your card before trusting any numbers:

```bash
LD_LIBRARY_PATH=. ./test-backend-ops test -b CUDA0 -o MUL_MAT,MUL_MAT_ID,MUL_MAT_FUSION,FLASH_ATTN_EXT,GATED_DELTA_NET
LD_LIBRARY_PATH=. ./llama-bench -m /path/to/model-Q4_K_M.gguf -ngl 99 -fa 1 -ub 512 -p 512 -n 128
```

If you benchmark with default settings, add `-lm none` (no mmap) or discard a warm-up run: the first prefill pass after a cold mmap load ramps up and otherwise skews parity comparisons.

## Option 2: build from source

Requires CMake 3.18+ and a CUDA 12.x toolkit (CUDA 13 dropped offline compilation for Pascal).

```bash
git clone https://github.com/average-user-887/llamascal.git
cd llamascal
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=61-real -DCMAKE_BUILD_TYPE=Release
cmake --build build -j"$(nproc)" --target llama-cli llama-server llama-bench llama-perplexity test-backend-ops
```

Release tags `p104-v11` to `p104-v22x` are git tags (`p104-v22x` = `d76195c`, tree-identical to `34d41a5` from PR #2). Rollback: `p104-v21` has no binary release, so the previous binary release is `p104-v17`; build `p104-v21` from its tag if you need the exact predecessor. `git diff upstream-base..<tag>` shows exactly what differs from stock `llama.cpp`.

## Serving configurations

Standard OpenAI-compatible server:

```bash
./llama-server -m model-Q4_K_M.gguf -ngl 99 -fa on -ctk f16 -ctv f16 -ub 512 \
  --cache-ram 1024 --host 127.0.0.1 --port 8080
```

MTP speculative serving (models with a Multi-Token Prediction head, e.g. `Qwen3.5-9B-MTP-Q4_K_M`, needs about 7.4 GiB at `-c 49152`, so an 8 GiB card):

```bash
P104_MTP_DRAFT_VOCAB=65536 ./llama-server -m Qwen3.5-9B-MTP-Q4_K_M.gguf \
  -ngl 99 -c 49152 -np 1 -fa on -ctk f16 -ctv f16 -ub 512 -bs \
  --spec-type draft-mtp --spec-draft-n-max 2 --cache-ram 1024 --host 127.0.0.1 --port 8080
```

`P104_MTP_DRAFT_VOCAB=N` restricts the MTP draft head to the first `N` vocabulary entries (requires backend sampling, `-bs`). The thermal and power settings used for the published numbers are in [VALIDATION.md](VALIDATION.md).

## Reporting results

Ran the benchmark on your own Pascal card? Open an issue with the *Pascal benchmark report* template.
