# Qwen4-35B-A3B on llama-server with Dual GPU (RTX 5060 Ti + RTX 3060) — Windows

Setup and troubleshooting guide for running a large GGUF model (Qwen4-35B-A3B,
MoE) on two consumer NVIDIA GPUs on Windows, using `llama-server` (llama.cpp),
with a 131072-token context — required for agentic tools such as Claude Code,
which send the full system prompt + tool definitions in every request.

This document summarises real problems encountered and their solutions, for
future reference.

> Portuguese version: https://github.com/luisfilipesilvasantos/qwen4-35b-llama-server-dual-gpu

## Hardware

- **RTX 5060 Ti 16GB** (Blackwell, sm_120) — PCIEX16_1 slot, also drives the
  display (desktop, browsers)
- **RTX 3060 12GB** — PCIEX16_2 slot, headless (no video output)
- Windows 11, NVIDIA driver with the WDDM model
- `llama-server.exe` (build b10144, CUDA 13.3)
- Model: `Qwen4-35B-A3B-UD-IQ3_S` (GGUF, i-quant)

## Problem 1 — GPU order is reversed

### Symptom

`nvidia-smi -L` and the default `nvidia-smi` output show the RTX 3060 as
`GPU 0` and the RTX 5060 Ti as `GPU 1`. But scripts with:

```bat
set CUDA_VISIBLE_DEVICES=0,1
```

combined with a `--tensor-split` that assumes GPU 0 is the larger one
(`--tensor-split 15,11` or `13,9`), end up giving the **larger** VRAM share to
the **3060 (12GB)**, not to the 5060 Ti (16GB). Result: out of memory, extreme
slowness, or failure to load the model.

### Diagnosis

```powershell
nvidia-smi -L
```

Check which UUID belongs to each physical GPU.

### Solution

Force the order with explicit UUIDs, instead of trusting the order that
`nvidia-smi`/the driver reports by default:

```bat
set CUDA_DEVICE_ORDER=PCI_BUS_ID
set CUDA_VISIBLE_DEVICES=GPU-<uuid-of-the-5060-ti>,GPU-<uuid-of-the-3060>
```

Replace the UUIDs with the ones from your own machine (obtained with
`nvidia-smi -L`). This line must come **before** the call to
`llama-server.exe` in the `.bat` file.

> **Note:** if you use a JSON launcher (e.g. Strata HotRod) with a `"gpu":
> [idx_a, idx_b]` field, the indices there refer to the order **after** the
> `CUDA_VISIBLE_DEVICES` above has been applied. If you change the GPU order
> in the `.bat`, review that field in the JSON as well, or you will silently
> reverse it again.

## Problem 2 — OOM in the compute buffers (short by ~1GB)

### Symptom

```
ggml_backend_cuda_buffer_type_alloc_buffer: allocating ... cudaMalloc failed: out of memory
graph_reserve: failed to allocate compute buffers
```

This is **not** the model weights or the KV cache failing — it is the compute
buffer (intermediate activations during the forward pass), typically a small
shortfall (on the order of ~1GB).

### Actual cause (in our case)

It was a secondary symptom of Problem 1 — with the GPU order swapped, the VRAM
distribution was so unbalanced that not even the compute buffer would fit. It
was resolved by fixing the GPU order.

### Possible cause (in general)

If it persists even with the correct GPU order: reduce `-ub` (ubatch size),
which directly controls the size of these buffers.

## Problem 3 — "CUDA Sysmem Fallback" (a check, not the final cause)

On Windows, since driver 536.40+, there is a feature that lets the GPU
"overflow" into system RAM over PCIe when VRAM runs out, **without raising an
error** — it just becomes slow (orders of magnitude slower than native VRAM).

### How to check

NVIDIA Control Panel → Manage 3D Settings → Global Settings → **"CUDA -
Sysmem Fallback Policy"**.

- **Driver Default / Prefer Sysmem Fallback**: allows silent fallback to RAM —
  it can mask insufficient-VRAM problems as "unexplained slowness" instead of
  a clear error.
- **Prefer No Sysmem Fallback**: forces an explicit OOM error when VRAM is not
  enough, instead of silently degrading. **Recommended for diagnosis** — if
  the model loads and runs well with this option, you know everything is
  genuinely in VRAM.

In our case, this policy was already set to "Prefer No Sysmem Fallback" and
was not the cause of the performance problem that followed — but it is always
worth confirming this point first, because it rules out a whole class of
problems.

## Problem 4 — Ping-pong between GPUs (the main problem)

### Symptom

Fast prefill (~2000-3000 tok/s) for the first ~27k tokens of context, then an
abrupt collapse to ~25-50 tok/s (not a gradual degradation — a cliff).

### Diagnosis

Monitor both GPUs during the request:

```powershell
nvidia-smi --query-gpu=index,name,utilization.gpu,clocks.sm,clocks.mem,power.draw,memory.used --format=csv -l 1
```

**Sign of the problem:** the two GPUs never work at the same time — one goes
to ~99% while the other stays at 0-2%, alternating, with long pauses between
turns. This indicates **sequential** processing between the two cards, not
parallel.

**Sign that it is fixed:** both GPUs at high utilisation (60-90%+)
**simultaneously**, with stable boost clocks (SM ~1900-2800 MHz depending on
the card).

### Cause

llama.cpp tries to use *pipeline parallelism* between GPUs (one GPU computes
layer N while the other is already preparing N+1, hiding PCIe transfer
latency). This requires extra buffers. If there is not enough memory for
those buffers, the mechanism is **silently disabled** mid-run — a sign of this
in the log, in an earlier attempt that actually failed:

```
sched_reserve: compute buffer allocation failed, retrying without pipeline parallelism
```

Without pipeline parallelism, each GPU has to wait for the other at every
layer transition — hence the performance collapse.

### Attempt that did NOT work

`--split-mode row` (instead of the default `layer`) failed with:

```
error loading model: device CUDA0 does not support split buffers
```

i-quant quants (such as `IQ3_S`) have no implemented support for this mode in
llama.cpp. There is no point insisting on this route with this type of quant.

### Solution that worked

Reduce `-ub` (micro-batch processing size) to free enough memory for pipeline
parallelism to stay active throughout the whole run:

```diff
- -ub 1024
+ -ub 256
```

This costs a bit of top speed (from ~2900 to ~2000 tok/s of prefill), but it
eliminates the collapse — a much better end result on long requests (context
close to 131k).

## Final working script

```bat
@echo off
REM QWEN4-35B-A3B - LLAMA SERVER (FAST CHAT / CLAUDE CODE)
REM RTX 5060 Ti 16GB (GPU 0) + RTX 3060 12GB (GPU 1)
REM CUDA_DEVICE_ORDER + UUIDs guarantee the correct GPU order.
REM -ub 256 keeps pipeline parallelism active between the two GPUs
REM (see "Problem 4" in this guide).

set CUDA_DEVICE_ORDER=PCI_BUS_ID
set CUDA_VISIBLE_DEVICES=GPU-<uuid-5060-ti>,GPU-<uuid-3060>

set LLAMA=C:\path\to\llama-server.exe
set MODEL=D:\path\to\Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf
set PORT=8080

echo CUDA_VISIBLE_DEVICES=%CUDA_VISIBLE_DEVICES%
echo 0 = RTX 5060 Ti, 1 = RTX 3060
echo Server: http://127.0.0.1:%PORT%
echo.

"%LLAMA%" ^
  --model "%MODEL%" ^
  --alias "claude-sonnet-4-6" ^
  --jinja ^
  --host 127.0.0.1 ^
  --port %PORT% ^
  -ngl 99 ^
  --tensor-split 13,9 ^
  -c 131072 ^
  -np 1 ^
  -b 1024 ^
  -ub 256 ^
  -fa on ^
  --cache-type-k q8_0 ^
  --cache-type-v q8_0 ^
  --reasoning-effort off ^
  --temp 0.2 ^
  --top-p 0.95 ^
  --metrics

pause
```

## Troubleshooting checklist (recommended order)

1. **Confirm the GPU UUIDs**: `nvidia-smi -L`. Make sure
   `CUDA_VISIBLE_DEVICES` uses UUIDs, not indices, and that the larger GPU
   comes first (matching the order of `--tensor-split`).
2. **Confirm the server loads without an OOM error** at startup. If it fails
   here, the problem is insufficient VRAM for the requested
   model+context+cache — reduce `--cache-type-k/v` to `q4_0`, or lower the
   context, or use a smaller model quant.
3. **Check the CUDA Sysmem Fallback policy** in the NVIDIA Control Panel.
   Set it to "Prefer No Sysmem Fallback" during diagnosis, so any VRAM
   problem produces an explicit error instead of silently degrading.
4. **Monitor both GPUs during a real request** with `nvidia-smi
   --query-gpu=...-l 1`. If one GPU stays close to 0% while the other is
   close to 100%, alternating — that is the ping-pong / pipeline parallelism
   problem. Reduce `-ub` (try 512, then 256, then 128).
5. **Wait for startup to complete** before sending requests — only after you
   see in the log:
   ```
   server_run_i: model loaded
   server_on_li: listening on http://127.0.0.1:8080
   ```
   131072-token contexts take longer to initialise than small contexts.
6. The **first message** of a session is always the slowest, because it
   includes the full prefill of the system prompt + tool definitions (in the
   case of Claude Code, typically ~120-130k tokens). Following messages in
   the same session reuse that already-processed prefix and are much faster.

## Notes on the "claude-sonnet-4-6" alias

The `--alias` and `--api-key` in these scripts are there so `llama-server`
presents itself as if it were the Anthropic API (llama-server supports an
Anthropic Messages API-compatible route, in addition to the
OpenAI-compatible API), allowing tools such as Claude Code to be pointed at
the local model instead of the cloud service. The alias name is arbitrary —
it does not make the local model behave like the real model, it is only an
identifier.

## Known limitations of this setup

- Two consumer GPUs without NVLink, connected over PCIe, managed by WDDM on
  Windows, have synchronisation overhead inherent to any GPU-splitting
  scheme. The `-ub` adjustment reduces this overhead but does not eliminate
  it completely.
- The RTX 5060 Ti also serves the desktop environment (browsers, Windows
  compositor). The free VRAM reported at idle can fluctuate with normal
  computer use, reducing the headroom available to the LLM. Closing
  browsers / disabling hardware acceleration in them before long sessions
  helps keep the headroom stable.
- Response times of several minutes for the first message of a session with
  a context close to 131k are expected on this hardware — on their own, they
  do not indicate a problem that needs fixing.
