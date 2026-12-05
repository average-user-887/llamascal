---
name: Pascal benchmark report
about: Share results from your own Pascal (sm_61) card
title: "[bench] <GPU> <model> <release>"
labels: benchmark
---

**GPU** (model, VRAM, power cap, driver version):

**Release or commit** (for example `p104-v22x`, or `git rev-parse --short HEAD`):

**Model and quant** (file name, for example `Qwen3.5-9B-Q4_K_M.gguf`):

**Command** (exact, including `-ub`, `-fa`, `-ngl`, context):

```
```

**Control** (stock `llama.cpp` or previous release) and **candidate** results, in A B B A order, tok/s per leg:

| Leg | Binary | pp512 | tg128 |
|---|---|---:|---:|
| A1 | | | |
| B1 | | | |
| B2 | | | |
| A2 | | | |

**Start and max GPU temperature**, and whether the card was otherwise idle:

**`test-backend-ops` result** (optional, `PASS` counts):
