# Parallel & Functional Programming — Systems Optimization Projects

Coursework from IIT Kanpur's PFP course, restructured around what each piece actually
demonstrates: cache-conscious data layout, lock-based concurrency at scale, SIMD/GPU
vectorization of the same algorithm across four execution models, and hardware-counter-driven
performance debugging. All results below are measured on the target systems (workstation /
GPU3), not estimated.

## Highlights

### 1. Lock scalability under contention (1 → 64 threads)
Implemented six mutual-exclusion primitives from scratch (Filter, Bakery, Spin, Ticket, Array
Queue lock, plus a `pthread_mutex` baseline) and benchmarked total time (µs) as thread count
scales from 1 to 64.

| Threads | Pthread Mutex | Filter | Bakery | Spin | Ticket | Array Q |
|---:|---:|---:|---:|---:|---:|---:|
| 1  | 27,623 | 9,489 | 35,779 | 19,511 | 25,240 | 35,648 |
| 2  | 197,029 | 536,510 | 907,601 | 251,022 | 337,595 | 448,044 |
| 4  | 1,331,244 | 3,659,954 | 2,866,611 | 1,889,985 | 2,291,367 | 1,696,825 |
| 8  | 6,007,981 | 27,262,646 | 14,701,399 | 13,879,543 | 13,364,365 | 6,914,654 |
| 16 | 27,856,798 | 184,014,556 | 88,538,564 | 90,989,841 | 105,151,179 | 40,513,317 |
| 32 | 126,342,094 | 1,873,039,595 | 1,073,732,840 | 752,278,351 | 555,600,952 | 222,109,864 |
| 64 | 504,773,573 | 20,416,131,000 | 13,000,567,000 | 9,072,054,128 | 4,500,367,000 | 988,328,000 |

**Finding:** simple spin-based locks (Filter, Spin) win at low contention (1–2 threads) but
degrade catastrophically past 8 threads — Filter lock alone goes from fastest to ~40x slower
than the Array Queue lock by 64 threads. `pthread_mutex` and the Array Queue lock are the only
two that scale predictably, because they avoid busy-waiting all threads on a single shared flag.
→ [`02-Cache-Optimization-and-Concurrency/03-Mutex-Lock-Implementations-Benchmark`](02-Cache-Optimization-and-Concurrency/03-Mutex-Lock-Implementations-Benchmark)

### 2. Diagnosing false sharing with `perf c2c`
A multithreaded word/line counter was slow under threading — root-caused with cache-to-cache
(`perf c2c`) hardware counter analysis rather than guesswork:
- Found a single hot cache line with **33.04% HITM** (cache line requested and modified by
  another core), traced to a per-thread `word_count` array where adjacent threads' counters
  shared a 64-byte cache line — classic false sharing.
- Also found a *true* sharing bottleneck: a global mutex locked/unlocked on every single word
  and every single line, serializing all threads regardless of the false-sharing fix.
- Fix: per-thread counters padded to a full cache line (`alignas(64)` + explicit padding), which
  the current source reflects.

→ [`02-Cache-Optimization-and-Concurrency/02-Parallel-Word-Count-False-Sharing`](02-Cache-Optimization-and-Concurrency/02-Parallel-Word-Count-False-Sharing)

### 3. Same algorithm, four execution models: Serial → OpenMP → SIMD → CUDA
Implemented parallel prefix sum four ways and benchmarked all four against each other at three
input sizes (median of 5 runs, time in ms):

| N | Serial | OpenMP | SSE | AVX2 |
|---:|---:|---:|---:|---:|
| 2²⁰ (1M) | 220 | 163 | 181 | 165 |
| 2²⁵ (33M) | 14,144 | 13,400 | 13,536 | 13,174 |
| 2³⁰ (1.07B) | 464,051 | 448,822 | 456,623 | 447,245 |

Then ported the same algorithm to CUDA as a two-pass block-scan kernel (per-block scan +
block-sum propagation kernel) — [`04-CUDA-GPU-Programming/02-Parallel-Prefix-Sum-CUDA`](04-CUDA-GPU-Programming/02-Parallel-Prefix-Sum-CUDA).

**Finding:** at this problem's arithmetic intensity, OpenMP/AVX2 gains over serial shrink from
~25% at 1M elements to under 4% at 1B elements — the workload becomes memory-bandwidth-bound
rather than compute-bound, so vector width stops mattering once you're bottlenecked on RAM
throughput.
→ [`03-SIMD-and-OpenMP-Optimization/02-Parallel-Prefix-Sum-SIMD`](03-SIMD-and-OpenMP-Optimization/02-Parallel-Prefix-Sum-SIMD)

### 4. CUDA stencil: finding that memcpy, not the kernel, was the bottleneck
A 3D stencil CUDA kernel appeared slow (128.5 ms) despite the kernel itself running in just
3.5 ms. Profiling with **Nsight Systems** showed `cudaMemcpy` host↔device transfers were
consuming the overwhelming majority of wall-clock time — the kernel was never the problem.
- Swept shared-memory tile sizes (1/2/4/8); tile size 8 gave the best kernel time.
- Switched host buffers to **pinned memory** (`cudaMallocHost`), enabling direct DMA transfer
  and bypassing the pageable→pinned staging copy — this cut overall wall-clock time
  significantly while kernel time stayed flat, confirming the transfer (not the compute) was
  the bottleneck.

→ [`04-CUDA-GPU-Programming/01-3D-Stencil-CUDA-Shared-Memory`](04-CUDA-GPU-Programming/01-3D-Stencil-CUDA-Shared-Memory)

### 5. Cache blocking for 3D cross-correlation
Naive vs. tiled 3D cross-correlation, block size swept and validated with PAPI hardware
counters rather than just wall-clock time:

| | Naive | Blocked (16×16×16) |
|---|---:|---:|
| Avg. time (10 runs) | 89.3 ms | 63.4 ms |
| L1/L2 cache misses (PAPI) | 363,504 | 183,953 |

**Finding:** 16×16×16 block size gave a ~29% runtime reduction and roughly halved cache misses
— confirmed the runtime gain is actually a cache-locality effect, not measurement noise, by
tying it back to the PAPI miss counts directly.
→ [`02-Cache-Optimization-and-Concurrency/01-3D-Cross-Correlation-Cache-Blocking`](02-Cache-Optimization-and-Concurrency/01-3D-Cross-Correlation-Cache-Blocking)

---

## Full structure

```
PFP-Assignments/
├── 02-Cache-Optimization-and-Concurrency/
│   ├── report.pdf
│   ├── 01-3D-Cross-Correlation-Cache-Blocking/
│   ├── 02-Parallel-Word-Count-False-Sharing/
│   └── 03-Mutex-Lock-Implementations-Benchmark/
├── 03-SIMD-and-OpenMP-Optimization/
│   ├── report.pdf
│   ├── 01-3D-Stencil-OpenMP/
│   ├── 02-Parallel-Prefix-Sum-SIMD/
│   ├── 03-3D-Gradient-SIMD/
│   └── 04-Constrained-Grid-Search-CPU/
└── 04-CUDA-GPU-Programming/
    ├── report.pdf
    ├── 01-3D-Stencil-CUDA-Shared-Memory/
    ├── 02-Parallel-Prefix-Sum-CUDA/
    ├── 03-Constrained-Grid-Search-CUDA/
    └── 04-2D-3D-Convolution-CUDA/
```

Each numbered subfolder contains the source code (and a `Makefile` or `run.sh` where
applicable). Each top-level `report.pdf` is the full write-up, including profiler screenshots
that aren't reproduced here.

Remaining problems not detailed above:
- **3D Stencil, OpenMP** — 7-point 3D stencil parallelized with OpenMP.
- **3D Gradient, SIMD** — scalar vs. SIMD-vectorized 3D gradient computation.
- **Constrained Grid Search (CPU / CUDA)** — brute-force search over a constrained parameter
  space, parallelized on CPU and ported to CUDA with chunked iteration to fit device memory
  limits.
- **2D/3D Convolution, CUDA** — basic vs. optimized CUDA kernels for 2D and 3D convolution.

## Building

Most C/C++ problems build via `make` inside their folder (binaries land in `bin/`). CUDA
(`.cu`) problems build/run via the included `run.sh` scripts and require `nvcc` + an NVIDIA GPU.
Some `Makefile`s pin `g++-11` for a specific lab workstation (CSEWS170) — see individual folders
if compilation fails on `g++`.
