# CUDA shared overhead in B1

**Start with the trace upload.** At 2^24 cycles the first upload took
73.7 ms (8.13 GB/s), about 0.6% of the 12.1 s prover time.
Copying rows into pinned buffers took 43.0 ms, and the first
device allocation alone took 20.9 ms. Both exceed the entire 13.2 ms
budget implied by the [80% bandwidth target](2585-cuda-scaffolding.md#performance).
The two registers scans together took 1.97 ms after upload.

## What repeats

- **Once per proof.** The first consumer of `ResidentTrace` uploads the
  physical rows. Later consumers in the same `ProofSession` reuse them.
  The first allocation is especially expensive on a new worker.
- **Once per admitted slot.** `DeviceSlot::prepare` checks free memory
  even with a resident trace. This check accounted for 0.216 ms of
  the 0.224 ms admission time at 2^24.
- **Once per scanner call.** A worker receives a request, uploads weights,
  allocates scratch, launches kernels and returns a host table. Spartan
  shift and instruction claim reduction would repeat these costs if they
  use the same prefix and suffix scans. A device round loop can keep its
  tables on the GPU. Table sizes and kernel times are family-specific.

## Upload

Median host times in ms. Each fresh proof started a process. For the
reuse measurement, each of three processes uploaded the same rows into
six successive sessions. The last five uploads per process reused the
worker and device pool, with fresh pinned buffers each time.

| Host interval | Fresh 2^22 | Reuse 2^22 | Fresh 2^24 | Reuse 2^24 |
| --- | ---: | ---: | ---: | ---: |
| Upload wall time | 39.41 | 18.65 | 73.73 | 48.53 |
| Device allocation | 19.50 | 0.007 | 20.91 | 0.007 |
| Allocate and free two pinned buffers | 8.40 | 8.40 | 8.72 | 8.20 |
| Copy rows into pinned buffers | 10.55 | 9.78 | 42.97 | 39.33 |
| Submit copies and record events | 0.22 | 0.18 | 0.73 | 0.70 |
| Wait for buffer reuse and final copies | 0.14 | 0.14 | 0.27 | 0.27 |

The first isolated 2^22 upload in each process spent about 55 ms copying
rows on the host. This slowdown did not recur in full proofs or subsequent
uploads. Its cause is unresolved.

Separate Nsight captures at 2^24 showed 20.97 ms of active trace copies
and 21.89 ms of gaps between them. The CPU can refill one pinned buffer
as the GPU reads the other. Adding device time to the host table would
double-count that overlap.

### Can larger chunks close the gap?

The same GPU sustained 56.7 GB/s in `cuda_probe --bandwidth`. Here are
wall times for 599,000,704 bytes of real rows on a CPU core local to the
GPU. Each test preallocated all buffers. The pinned source was filled
before timing. The staged path includes filling both buffers as it runs.

| Copy path | 1 MiB chunks | 4 MiB (B1) | 16 MiB chunks |
| --- | ---: | ---: | ---: |
| Pinned source to GPU, synchronize each chunk | 13.73 ms | 11.40 ms | 10.78 ms |
| Host copy into alternating pinned buffers, GPU idle | 21.13 ms | 22.72 ms | 35.94 ms |
| B1 double-buffered upload | 40.91 ms | 40.77 ms | 37.51 ms |

The profiled staged path reached 56.6 GB/s **during copies** at 16 MiB,
up from 28.3 GB/s at 4 MiB. Gaps grew from 19.9 to 26.5 ms. The resulting
unprofiled rate rose from 14.7 to 16.0 GB/s, well below 45.36 GB/s.
Binding the process to the other socket gave 14.7 and 15.9 GB/s.

**Next experiment.** Test parallel fills of the existing bounded staging
buffers and measure the complete upload. Measure pool and pinned-buffer
reuse separately across proofs. Keep cold allocation in the single-proof
comparison and retain admission and buffer lifetime checks. Moving a cost
outside the upload span alone cannot improve prover time.

## Registers claim reduction

Median host times in ms. The full-proof columns sum the member spans
within each proof and exclude the nested trace upload. The resident
columns time the isolated kernel from preparation through output claims
with the trace already on the device. The latter also changes worker
warmth, CPU load, challenges and profiling, so the difference does not
isolate a single cost.

| Interval | Proof 2^22 | Resident 2^22 | Proof 2^24 | Resident 2^24 |
| --- | ---: | ---: | ---: | ---: |
| Registers total | 2.667 | 1.777 | 4.859 | 3.973 |
| Admission | 0.238 | 0.078 | 0.224 | 0.094 |
| Q scan | 0.326 | 0.239 | 0.930 | 0.650 |
| Fold scan | 0.449 | 0.287 | 1.050 | 0.710 |
| Remaining member work | 1.415 | 1.162 | 2.673 | 2.515 |

The following intervals are inside the scans. Each row combines Q and
fold before taking the median. Dispatch measures the round trip outside
the worker's scan function. Caller work includes preparing requests and
combining partial results.

| Host interval across both scans | Proof 2^22 | Resident 2^22 | Proof 2^24 | Resident 2^24 |
| --- | ---: | ---: | ---: | ---: |
| Caller work | 0.048 | 0.106 | 0.208 | 0.198 |
| Dispatch and reply | 0.109 | 0.051 | 0.093 | 0.063 |
| Encode weights and decode results | 0.170 | 0.051 | 0.316 | 0.100 |
| Allocate and release device scratch | 0.046 | 0.009 | 0.238 | 0.012 |
| Upload weights including synchronization | 0.071 | 0.028 | 0.095 | 0.035 |
| Submit kernels | 0.068 | 0.008 | 0.073 | 0.013 |
| Prepare host result buffers | 0.154 | 0.137 | 0.308 | 0.254 |
| Readback including waits | 0.126 | 0.135 | 0.640 | 0.680 |

At 2^24 Nsight measured 0.453 ms for Q including reduction and 0.430 ms
for fold. Result buffer preparation starts after launch and can overlap
the kernels. Of 0.595 ms in the two host readback calls, 0.547 ms overlapped
running kernels. The four explicit stream synchronizations for weight
uploads and readbacks took 0.020 ms in total. The GPU spent only 0.011 ms
copying results back.
Optimizing the return transfer alone would address very little of the
time charged to readback.

## Measurement scope

- B1 `789bab9520b2fa6f0de771d5595eee527dda6d10`, release, Dory clear,
  Strict, one RTX 5090, driver 620.73.04, CUDA 13.1, EPYC 9754 with
  122 Rayon threads. SHA-256 chain at 1,111 and 4,446 iterations produced
  149,709,504 and 599,000,704 bytes of unpadded rows.
- Per scale, one control, three proofs with temporary host timestamps and
  three [Nsight Systems captures](../book/src/dev/cuda.md#separating-driver-calls-from-gpu-work)
  of the control binary. All 14 proofs verified with the CUDA scanner.
  Control uploads took 38.87 and 74.50 ms. The host timestamps bracketed
  the worker operations and were flushed after release.
- Three independent resident runs per scale on the same rows, each with
  10 warmups and 30 samples using fixed challenges. Every round and output
  matched the optimized CPU kernel. Direct evaluation checked final claims.
- The copy controls rotated operation order and discarded the first
  iteration, which also checked the returned bytes. Each CPU binding had
  three processes with five samples per chunk size and a separate Nsight
  run. Binding controls CPU affinity. It does not verify page placement.
- Each table reports independent medians. Components need not sum to the
  total. These are diagnostic measurements on one host. No runtime
  change or end-to-end speedup is claimed.
