# Whiteout completion tail on macpro

**All measurements are NOISY.** The 1-minute load exceeded 4 throughout the sampled endpoints. Times are medians in milliseconds, with **1 thread / 16 threads** for verification. Proving used the full pool. Each workload ran in a fresh process with the release `akita_zk_e2e` benchmark `benchmark::clear_vs_akita_zk`, K16, `JOLT_BENCH_PROVE_ITERS=3` and `JOLT_BENCH_VERIFY_ITERS=41`. Proof size is the benchmark's serialized sample. Randomized proofs vary slightly in length.

The main tables use the final workload-grouped run. Base is `1f8b920d6`. Lowered adds only the change from `5dd2ad246`. Both use Akita `65f48afd2` and the same base clear measurement. Clear, direct and offload use `9c19280ea` with Akita `f4a11120f` and the lowering merge `9c8e44baf`. Direct uses the historical matrix-scan override on that binary. Current builds scan by default and select offload with `JOLT_ZK_OFFLOAD_TAIL=1`. The base and lowered test binaries had distinct SHA-1 hashes starting with `622075f3` and `75829a9e`.

## ZK overhead

Each overhead subtracts the corresponding clear median. Savings subtract offloaded verification from direct verification at the same pin. Negative savings mean a slowdown.

| Workload | T | Base | Lowered | Direct | Offload | Tail savings |
| --- | --- | --- | --- | --- | --- | --- |
| sha2 | 2^12 | 8.741 / 5.541 | 8.187 / 4.942 | 8.008 / 3.622 | 7.453 / 4.136 | 0.555 / -0.513 |
| fib80000 | 2^20 | 9.554 / 5.935 | 8.460 / 4.909 | 8.391 / 4.793 | 8.349 / 5.324 | 0.042 / -0.531 |
| fib1280000 | 2^24 | 11.844 / 5.812 | 10.317 / 4.529 | 10.673 / 5.378 | 10.218 / 4.945 | 0.454 / 0.433 |

The measured revision offloaded every packaged tail from 2^12 through 2^26. The decision prioritizes one-thread latency and accepts about 5% more proof bytes. All three sampled sizes saved one-thread time in the final run, though the 0.042 ms Fib 20 difference is inconclusive. The other sizes are an extrapolation. The Aux lookup groups layouts by their Z and Aux arities, so layouts sharing a row use the largest required stream. The full pool was slower on SHA-2 and Fib 20 in the final run. Use direct mode when prioritizing those full-pool workloads or smaller proofs.

At one thread the scan fell from 2.50–2.65 ms to below 0.001 ms. The completion PCS opening rose from 4.23–4.27 ms to 6.36–6.61 ms, consuming most of the savings. Lowering reduced relation construction from 0.87–1.22 ms to 0.33–0.42 ms. Reaching 5 ms of overhead still needs 2.45, 3.35 and 5.22 ms respectively. The completion opening alone exceeds 5 ms. At Fib 24 the masked prefix also costs 13.52 ms against 11.55 ms for clear stage 8. Those are the two main targets for further profiling.

## Final run

The load columns contain the 1-, 5- and 15-minute averages from `sysctl -n vm.loadavg`.

| Workload | Variant | Verify | Prove | Bytes | Load before | Load after |
| --- | --- | --- | --- | --- | --- | --- |
| sha2 | base-clear | 4.449 / 3.616 | 162.934 | 87069 | 11.06 27.62 32.29 | 11.06 27.62 32.29 |
| sha2 | base | 13.190 / 9.156 | 426.455 | 102513 | 11.06 27.62 32.29 | 10.81 27.30 32.15 |
| sha2 | lowered | 12.636 / 8.558 | 434.532 | 102532 | 10.81 27.30 32.15 | 11.87 27.24 32.10 |
| sha2 | clear | 4.605 / 4.388 | 204.661 | 87069 | 11.87 27.24 32.10 | 11.88 26.99 31.98 |
| sha2 | direct | 12.613 / 8.011 | 464.368 | 102495 | 11.88 26.99 31.98 | 11.57 26.67 31.84 |
| sha2 | offload | 12.058 / 8.524 | 505.793 | 107977 | 11.88 26.99 31.98 | 11.88 26.99 31.98 |
| fib80000 | base-clear | 9.835 / 4.929 | 614.189 | 94199 | 11.57 26.67 31.84 | 17.29 27.61 32.14 |
| fib80000 | base | 19.389 / 10.864 | 873.006 | 109214 | 17.29 27.61 32.14 | 17.66 27.52 32.08 |
| fib80000 | lowered | 18.294 / 9.838 | 831.667 | 109236 | 17.66 27.52 32.08 | 17.93 27.41 32.02 |
| fib80000 | clear | 9.931 / 5.000 | 575.914 | 94199 | 17.93 27.41 32.02 | 16.98 27.05 31.87 |
| fib80000 | direct | 18.322 / 9.792 | 820.900 | 109218 | 17.30 26.95 31.80 | 16.55 26.64 31.66 |
| fib80000 | offload | 18.280 / 10.324 | 947.979 | 114705 | 16.98 27.05 31.87 | 17.30 26.95 31.80 |
| fib1280000 | base-clear | 12.278 / 6.269 | 3838.849 | 101586 | 16.55 26.64 31.66 | 19.31 26.64 31.55 |
| fib1280000 | base | 24.123 / 12.081 | 4042.711 | 112552 | 19.31 26.64 31.55 | 21.09 26.58 31.41 |
| fib1280000 | lowered | 22.596 / 10.798 | 4184.365 | 112562 | 21.09 26.58 31.41 | 20.40 26.06 31.11 |
| fib1280000 | clear | 12.116 / 6.137 | 3766.102 | 101586 | 20.40 26.06 31.11 | 19.86 25.60 30.83 |
| fib1280000 | direct | 22.788 / 11.514 | 4120.629 | 112510 | 21.30 25.64 30.75 | 21.52 25.38 30.54 |
| fib1280000 | offload | 22.334 / 11.081 | 4035.314 | 118039 | 19.86 25.60 30.83 | 21.30 25.64 30.75 |

## Verifier phases

Phase medians need not sum to total medians. The nested table breaks down the tail. Scan and pad adjoint are included in fused sumcheck.

| Workload | Variant | preamble | stages_1_to_7 | stage8 | unattributed |
| --- | --- | --- | --- | --- | --- |
| sha2 | base-clear | 0.087 / 0.087 | 0.781 / 0.772 | 3.565 / 2.745 | 0.005 / 0.006 |
| sha2 | clear | 0.089 / 0.089 | 0.808 / 0.805 | 3.687 / 3.401 | 0.006 / 0.007 |
| fib80000 | base-clear | 0.022 / 0.021 | 0.543 / 0.540 | 9.290 / 4.364 | 0.006 / 0.007 |
| fib80000 | clear | 0.020 / 0.018 | 0.541 / 0.528 | 9.355 / 4.461 | 0.006 / 0.006 |
| fib1280000 | base-clear | 0.022 / 0.021 | 0.555 / 0.563 | 11.688 / 5.655 | 0.007 / 0.007 |
| fib1280000 | clear | 0.021 / 0.021 | 0.540 / 0.549 | 11.549 / 5.562 | 0.006 / 0.007 |

| Workload | Variant | shape_and_pad_layout | stages_replay | masked_prefix_akita | finish_relation | verify_claims | akita_zk_tail | unattributed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sha2 | base | 0.087 / 0.088 | 0.833 / 0.857 | 3.629 / 2.317 | 0.868 / 0.874 | 0.007 / 0.007 | 7.769 / 5.095 | 0.003 / 0.004 |
| sha2 | lowered | 0.091 / 0.091 | 0.863 / 0.866 | 3.467 / 2.102 | 0.335 / 0.352 | 0.008 / 0.008 | 7.884 / 5.141 | 0.003 / 0.004 |
| sha2 | direct | 0.088 / 0.087 | 0.845 / 0.862 | 3.461 / 1.967 | 0.339 / 0.341 | 0.008 / 0.008 | 7.834 / 4.730 | 0.003 / 0.004 |
| sha2 | offload | 0.088 / 0.086 | 0.827 / 0.812 | 3.361 / 1.961 | 0.326 / 0.336 | 0.007 / 0.007 | 7.448 / 5.229 | 0.003 / 0.003 |
| fib80000 | base | 0.024 / 0.025 | 0.648 / 0.653 | 9.766 / 4.278 | 1.107 / 1.098 | 0.008 / 0.008 | 7.841 / 4.785 | 0.004 / 0.005 |
| fib80000 | lowered | 0.023 / 0.022 | 0.637 / 0.628 | 9.440 / 4.012 | 0.393 / 0.399 | 0.008 / 0.008 | 7.812 / 4.759 | 0.003 / 0.004 |
| fib80000 | direct | 0.025 / 0.023 | 0.651 / 0.659 | 9.418 / 3.951 | 0.396 / 0.402 | 0.008 / 0.008 | 7.833 / 4.744 | 0.004 / 0.005 |
| fib80000 | offload | 0.024 / 0.024 | 0.663 / 0.652 | 9.461 / 3.971 | 0.399 / 0.403 | 0.008 / 0.008 | 7.712 / 5.201 | 0.004 / 0.005 |
| fib1280000 | base | 0.025 / 0.025 | 0.677 / 0.691 | 14.143 / 5.420 | 1.223 / 1.207 | 0.009 / 0.009 | 8.030 / 4.653 | 0.004 / 0.005 |
| fib1280000 | lowered | 0.023 / 0.021 | 0.641 / 0.645 | 13.487 / 5.060 | 0.415 / 0.412 | 0.008 / 0.008 | 7.964 / 4.633 | 0.003 / 0.005 |
| fib1280000 | direct | 0.025 / 0.025 | 0.671 / 0.674 | 13.634 / 5.473 | 0.427 / 0.430 | 0.009 / 0.009 | 8.030 / 4.948 | 0.004 / 0.005 |
| fib1280000 | offload | 0.025 / 0.024 | 0.663 / 0.664 | 13.520 / 4.977 | 0.426 / 0.425 | 0.008 / 0.009 | 7.678 / 4.892 | 0.003 / 0.004 |

| Workload | Variant | Sigma | Projection | Product | Fused | Scan | Pad adjoint | Completion PCS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sha2 | base | 0.025 / 0.025 | 0.003 / 0.003 | 0.001 / 0.001 | 3.121 / 1.259 | 2.493834 / 0.758750 | 0.070 / 0.116 | 4.171 / 3.430 |
| sha2 | lowered | 0.027 / 0.028 | 0.003 / 0.003 | 0.002 / 0.002 | 3.131 / 1.262 | 2.497958 / 0.728041 | 0.072 / 0.125 | 4.257 / 3.442 |
| sha2 | direct | 0.025 / 0.024 | 0.003 / 0.003 | 0.002 / 0.001 | 3.121 / 1.186 | 2.497750 / 0.753209 | 0.071 / 0.116 | 4.235 / 3.000 |
| sha2 | offload | 0.022 / 0.023 | 0.003 / 0.003 | 0.001 / 0.001 | 0.606 / 0.497 | 0.000042 / 0.000042 | 0.070 / 0.143 | 6.360 / 4.258 |
| fib80000 | base | 0.030 / 0.031 | 0.003 / 0.003 | 0.002 / 0.002 | 3.089 / 1.018 | 2.505125 / 0.658625 | 0.075 / 0.127 | 4.246 / 3.256 |
| fib80000 | lowered | 0.029 / 0.030 | 0.003 / 0.003 | 0.002 / 0.002 | 3.096 / 1.090 | 2.518417 / 0.682500 | 0.075 / 0.133 | 4.208 / 3.211 |
| fib80000 | direct | 0.029 / 0.029 | 0.003 / 0.003 | 0.002 / 0.002 | 3.089 / 1.036 | 2.507917 / 0.647250 | 0.075 / 0.129 | 4.249 / 3.183 |
| fib80000 | offload | 0.030 / 0.030 | 0.003 / 0.003 | 0.002 / 0.002 | 0.580 / 0.461 | 0.000125 / 0.000083 | 0.075 / 0.146 | 6.612 / 4.212 |
| fib1280000 | base | 0.031 / 0.030 | 0.003 / 0.003 | 0.002 / 0.002 | 3.276 / 1.045 | 2.646750 / 0.629834 | 0.076 / 0.124 | 4.291 / 3.107 |
| fib1280000 | lowered | 0.030 / 0.031 | 0.003 / 0.003 | 0.001 / 0.001 | 3.257 / 1.058 | 2.642125 / 0.618125 | 0.076 / 0.110 | 4.200 / 3.096 |
| fib1280000 | direct | 0.029 / 0.030 | 0.003 / 0.003 | 0.002 / 0.002 | 3.265 / 1.157 | 2.650500 / 0.702000 | 0.077 / 0.127 | 4.270 / 3.287 |
| fib1280000 | offload | 0.032 / 0.031 | 0.003 / 0.003 | 0.002 / 0.002 | 0.609 / 0.467 | 0.000125 / 0.000042 | 0.077 / 0.119 | 6.545 / 3.958 |

## Earlier passes and sensitivity to load

The first pass grouped by build. Its direct control used the same direct schedule in a regenerated recursive-family catalog before the original direct manifest was restored. Full-pool savings changed sign between passes. The clear median sometimes exceeded ZK under different loads, so the data do not establish a consistent parallel speedup.

| Workload | Variant | Verify | Prove | Bytes | Load before | Load after |
| --- | --- | --- | --- | --- | --- | --- |
| sha2 | base-clear | 4.784 / 7.078 | 227.208 | 87069 | 23.10 60.08 50.25 | 23.10 60.08 50.25 |
| sha2 | base | 13.194 / 8.304 | 357.385 | 102524 | 9.04 18.88 31.98 | 9.04 18.88 31.98 |
| sha2 | lowered | 13.045 / 13.142 | 1139.946 | 102511 | 16.14 16.38 23.68 | 17.89 16.75 23.72 |
| sha2 | clear | 11.313 / 7.339 | 397.066 | 87069 | 21.32 18.11 21.58 | 21.85 18.27 21.62 |
| sha2 | direct | 12.875 / 9.151 | 432.329 | 102506 | 11.43 16.18 19.68 | 11.24 16.06 19.62 |
| sha2 | offload | 12.529 / 8.445 | 515.144 | 108026 | 16.56 16.86 19.78 | 17.00 16.95 19.79 |
| fib80000 | base-clear | 10.079 / 7.606 | 1262.319 | 94199 | 23.10 60.08 50.25 | 22.28 58.68 49.87 |
| fib80000 | base | 19.140 / 11.143 | 724.469 | 109212 | 9.04 18.88 31.98 | 10.00 18.91 31.92 |
| fib80000 | lowered | 18.633 / 10.999 | 1564.807 | 109166 | 17.89 16.75 23.72 | 19.76 17.18 23.80 |
| fib80000 | clear | 10.943 / 13.671 | 1657.649 | 94199 | 21.85 18.27 21.62 | 21.59 18.34 21.61 |
| fib80000 | direct | 18.538 / 12.698 | 1016.569 | 109163 | 11.24 16.06 19.62 | 12.66 16.28 19.67 |
| fib80000 | offload | 18.168 / 10.157 | 957.554 | 114651 | 17.00 16.95 19.79 | 17.48 17.05 19.81 |
| fib1280000 | base-clear | 12.655 / 11.959 | 6719.320 | 101586 | 22.28 58.68 49.87 | 23.37 55.47 49.01 |
| fib1280000 | base | 23.739 / 12.131 | 3868.656 | 112572 | 10.00 18.91 31.92 | 13.89 19.19 31.71 |
| fib1280000 | lowered | 24.688 / 21.822 | 8365.730 | 112531 | 19.76 17.18 23.80 | 26.57 19.21 24.27 |
| fib1280000 | clear | 13.195 / 15.469 | 8856.616 | 101586 | 21.59 18.34 21.61 | 25.56 19.62 21.94 |
| fib1280000 | direct | 23.052 / 12.503 | 4455.981 | 112575 | 12.66 16.28 19.67 | 16.56 16.86 19.78 |
| fib1280000 | offload | 22.479 / 11.706 | 4347.949 | 118007 | 17.48 17.05 19.81 | 19.47 17.54 19.93 |

The first workload-grouped repeat reused the lowered executable for the base ZK archive. Those three mislabeled runs are excluded. Their before and after loads were SHA-2 13.00→12.76, Fib 20 14.02→15.38 and Fib 24 17.89→20.93 (1-minute averages). The remaining measurements follow.

| Workload | Variant | Verify | Prove | Bytes | Load before | Load after |
| --- | --- | --- | --- | --- | --- | --- |
| sha2 | base-clear | 4.493 / 3.673 | 161.987 | 87069 | 13.00 23.82 26.37 | 13.00 23.82 26.37 |
| sha2 | lowered | 12.843 / 8.814 | 523.981 | 102564 | 12.76 23.59 26.27 | 13.82 23.63 26.27 |
| sha2 | clear | 4.426 / 3.445 | 166.997 | 87069 | 13.82 23.63 26.27 | 13.82 23.63 26.27 |
| sha2 | direct | 12.917 / 8.379 | 432.680 | 102530 | 13.82 23.63 26.27 | 13.60 23.42 26.18 |
| sha2 | offload | 12.789 / 8.982 | 545.221 | 108014 | 13.60 23.42 26.18 | 13.15 23.16 26.07 |
| fib80000 | base-clear | 10.178 / 5.654 | 614.649 | 94199 | 13.15 23.16 26.07 | 14.02 23.18 26.06 |
| fib80000 | lowered | 18.771 / 12.798 | 927.908 | 109230 | 15.38 23.31 26.09 | 15.99 23.30 26.07 |
| fib80000 | clear | 9.866 / 5.711 | 678.536 | 94199 | 15.99 23.30 26.07 | 15.35 23.05 25.97 |
| fib80000 | direct | 18.484 / 10.742 | 989.274 | 109214 | 15.35 23.05 25.97 | 15.65 22.85 25.86 |
| fib80000 | offload | 18.583 / 14.846 | 1637.298 | 114670 | 15.65 22.85 25.86 | 16.55 22.92 25.87 |
| fib1280000 | base-clear | 12.361 / 7.475 | 5344.001 | 101586 | 16.55 22.92 25.87 | 17.89 22.70 25.70 |
| fib1280000 | lowered | 23.125 / 14.550 | 7923.973 | 112602 | 20.93 22.92 25.67 | 23.11 23.33 25.72 |
| fib1280000 | clear | 12.687 / 8.608 | 5761.313 | 101586 | 23.11 23.33 25.72 | 25.39 23.90 25.85 |
| fib1280000 | direct | 26.938 / 32.668 | 10100.478 | 112572 | 25.39 23.90 25.85 | 29.29 25.14 26.21 |
| fib1280000 | offload | 24.850 / 36.312 | 14156.373 | 118021 | 29.29 25.14 26.21 | 34.32 27.21 26.91 |
