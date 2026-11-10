# Shared native Outer source

This isolated candidate extends the validated Product/ICR/Input source to stage 1.
It is not an accepted performance change. Adoption requires all three Outer
phases, the downstream consumers, and an inclusive verified full-proof comparison.

The canonical Outer extractor runs once per projected row. It produces the
existing64-byte Input/Product core,24-byte lookup sidecar and48-byte Outer
supplement. The supplement holds mapped PC, RAM address/read/write and the
canonical truncated Product magnitude. Packed flags preserve the existing low
ten bits, add the exact Outer booleans, and carry Product sign. In particular,
Outer ShouldJump on a missing successor is not inferred from Product NextIsNoop.
The two successor PC columns use guarded source reads inside the logical domain.

The source contains its explicit joint prefix and one tail representative.
Final buffers are initialized directly, without a full host source mirror.
A capacity decline happens before publication and retains CPU Outer; Product can
then attempt its smaller independent source. Other failures abort the proof.
Only the fully initialized core/lookup owner is parked for Product during Outer
preparation. Product checks exact trace/preprocessing identity and logical cycles.
The Outer-only supplement is released after completed opening evaluation; the
lookup sidecar and core retain their existing stage2/stage3 release points.

Uniskip groups rows by the canonical fifteen-bit guard category. A bounded
count/scatter pass over compact categories writes row indices directly to their
final device buffer. Each group contains at most 256 rows; weighted native
columns are reduced before applying the nine canonical B-node descriptors and
extended A guards. The four conditional constant masses preserve both B flag
selectors without assuming those flags are fixed within a guard category.

Group metadata is bounded:4 bytes per row for device indices, at most8 bytes
per row each for host and device descriptors. At most64 count/scatter jobs use
two128KiB histograms each. Native source/category plus overlapping metadata is
at most158 bytes per row; histograms and bounded partial windows fit the64MiB
scratch allowance. All group metadata drops before remainder preparation.

Remainder preparation keeps only a category and two B values per explicit row.
Its first bind collapses the stream bit and produces the next message together.
The result uses the existing resident pair implementation shared with Product;
no second dense bind or product-endpoint shader is introduced. The pair owner
hands off to CPU below4096 rows. Existing pair profiling spans record
`owner=outer` or `owner=product` to distinguish the two actual callers.

The first-bind overlap is136-byte source,2-byte category,32-byte B pair and
32-byte next A/B output:202 bytes per cycle (25.25GiB at2^27), plus 64MiB
combined scratch. The initial opening-only commit used the CPU remainder's
canonical allocation bound (approximately218 bytes per row); the complete
candidate bypasses those CPU allocations before they occur.

Opening columns follow the canonical declaration. The CPU retains its
small-scalar and signed-product accumulators through a shared native-value
visitor. The GPU resolves compact column locations, uses the existing field
conversions, and reduces split equality blocks. PrefixCycleWeights supplies the
constant-suffix singleton, including the final actual row for a full prefix.
Fallible GPU work completes in finish_rounds; output_claims reads an exact-point
cache and performs no device work.

The independent oracle reuses the existing structured trace fixture and canonical
matrix reference. It covers an odd physical prefix, exceptional equality,
native-to-CPU handoff, all Outer opening values, and exact source identity through Product handoff.
No Cargo, shader compilation or GPU checks were run while preparing this source.


## Current isolated SIMD-column candidate

Restored on combined source `72e1d426b` without changing its Registers, RAM,
weighted-histogram or K256 owners. The restored files match held `d4c6bde2`,
including its bounded GPU partial reduction; the registry adds only the paired
Outer factory. This remains an isolated measurement candidate.

The uniskip kernel assigns column `sg + 8*k` to SIMD group `sg`. Its 32 lanes
sum the same at-most 256 category rows in lane-strided order, then use the existing
canonical `simd_merge`. All 256 threads first publish cycle weights, row indices
and mass categories; one final barrier publishes all 21 weighted columns before
the unchanged nine-node formulas read them. Thus 42 full-threadgroup barriers
become two. Each column still contains at most 256 canonical accumulator terms.

Shared memory is 6,480 bytes: 256 field weights, two 256-word index arrays and 21
field outputs. Existing reflected SIMD32 / 256-thread and device memory admission
remains authoritative. Source 136B/row, the 202B/row phase peak plus 64MiB scratch,
category grouping, stage1-to-stage2 carry, analytical tails, all 35 openings and
resident continuation retain their held owners and lifetimes. No extra witness
pass, descriptor formula, dispatch, wait or diagnostic selector is added.

The earlier diagnostic measured uniskip read/sum at roughly47 microseconds and
wait intervals totaling 0.518 seconds, including submission and GPU execution.
It explains why smaller readback did not improve the complete interval; it does
not identify a CPU residual. This change targets synchronization within the
existing GPU operation. No gain is claimed before current-source verification
and inclusive stage1+stage2+Input/full-proof measurement.
