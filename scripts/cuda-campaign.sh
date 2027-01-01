#!/usr/bin/env bash
# Two RTX 5090s. Run from the Jolt checkout with the candidate revision as $1.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
candidate=$(git rev-parse --verify "${1:-HEAD}^{commit}")
baseline=9413a551623dc5ea0ebf8c75c8f854d3d98e22dc
git cat-file -e "$baseline^{commit}" 2>/dev/null || git fetch origin "$baseline"
mkdir -p benchmark-runs
out=$(mktemp -d "$PWD/benchmark-runs/cuda-campaign-XXXXXXXX")
scratch=$(mktemp -d)
cleanup() {
  for side in candidate baseline; do
    if [[ -d "$scratch/$side" ]]; then
      git worktree remove --force "$scratch/$side"
    fi
  done
  rm -rf -- "$scratch"
}
trap cleanup EXIT

{
  echo "## CUDA campaign on sha2-chain"
  echo
  echo "- Candidate \`$candidate\`"
  echo "- PR #1618 \`$baseline\` with output-claim spans and jac_add and jac_double forced inline for sm_120"
  awk '/^model name/ { sub(/^[^:]*:[[:space:]]*/, ""); print "- CPU " $0; exit }' /proc/cpuinfo
  nvidia-smi --query-gpu=index,name,driver_version --format=csv,noheader | sed 's/^/- GPU /'
  nvcc --version | sed -n 's/^Cuda compilation tools, /- nvcc /p'
} >"$out/report.md"
git worktree add --detach "$scratch/candidate" "$candidate"
git worktree add --detach "$scratch/baseline" "$baseline"
git -C "$scratch/baseline" apply - <<'PATCH'
--- a/crates/jolt-prover/src/driver.rs
+++ b/crates/jolt-prover/src/driver.rs
@@ -387,10 +387,13 @@ macro_rules! __stage_member {
     };
-    (extract required $member:ident, $inputs:expr) => {
-        $member.inner.output_claims(&$inputs.$member)?
+    (extract required $member:ident, $relation:ident, $inputs:expr) => {
+        ::tracing::info_span!(concat!(stringify!($relation), "::output_claims"))
+            .in_scope(|| $member.inner.output_claims(&$inputs.$member))?
     };
-    (extract optional $member:ident, $inputs:expr) => {
-        $crate::driver::extract_optional(
-            $member.as_mut().map(|__kernel| &mut *__kernel.inner),
-            $inputs.$member.as_ref(),
-        )?
+    (extract optional $member:ident, $relation:ident, $inputs:expr) => {
+        ::tracing::info_span!(concat!(stringify!($relation), "::output_claims")).in_scope(|| {
+            $crate::driver::extract_optional(
+                $member.as_mut().map(|__kernel| &mut *__kernel.inner),
+                $inputs.$member.as_ref(),
+            )
+        })?
     };
@@ -530,3 +533,3 @@ macro_rules! impl_stage_prover {
                 let __output_claims = $output_claims {
-                    $($member: $crate::driver::__stage_member!(extract $presence $member, inputs),)+
+                    $($member: $crate::driver::__stage_member!(extract $presence $member, $relation, inputs),)+
                 };
PATCH
sed -i -E 's/__noinline__ void (jac_add|jac_double)\(/__forceinline__ void \1(/' \
  "$scratch/baseline/crates/jolt-kernels/src/cuda/kernels/msm.cu"

export JOLT_CUDA_ARCH=sm_120 JOLT_CUDA_ARCHS=120
# Pin the sha2-chain input sizes used by #1618 at each scale.
declare -A operations=([22]=1111 [24]=4446)
for side in candidate baseline; do
  (
    cd "$scratch/$side"
    target=${CARGO_TARGET_DIR:-target}
    cargo build --locked --release -p jolt-prover --features profiling,cuda
    cp "$target/release/jolt-prover" "$scratch/$side-profile"
    # PR #1618 predates jolt.success. Each guest needs its own SDK and linker script.
    if [[ $side == candidate ]]; then
      scripts/cuda-e2e.sh --two-devices 2>&1 | tee "$out/strict-e2e.log"
    else
      cargo build --locked -p jolt --bin jolt
    fi
    JOLT_PATH="$target/debug/jolt" "$scratch/$side-profile" prepare --name sha2-chain \
      --operations "${operations[22]},${operations[24]}" \
      --guest-target-dir "$PWD/target/campaign-guests" --out "$out/$side"
  )
done
measure() {
  local side=$1 count=$2 scale=$3 rep=$4 backend=optimized
  local -a flags=()
  if ((count)); then
    backend=cuda
    if [[ $side == baseline ]]; then
      flags=(--gpus "$count")
    elif ((count == 1)); then
      flags=(--gpus 0 --cuda-strict)
    else
      flags=(--gpus "0,1" --cuda-strict)
    fi
  fi
  local dest="$out/$scale-$side-$count-$rep"
  mkdir "$dest"
  (
    cd "$scratch/$side"
    "$scratch/$side-profile" profile --format chrome --name sha2-chain --scale "$scale" \
      --guest-elf "$out/$side/guest.elf" --input-file "$out/candidate/input-${operations[$scale]}.bin" \
      --backend "$backend" "${flags[@]}" | tee "$dest/profile.log"
    local latest="benchmark-runs/latest_modular_sha2_chain_${scale}_$backend"
    cp "$latest"/{trace,summary}.json "$dest/"
  )
}
for scale in 22 24; do
  for rep in 1 2 3; do
    measure candidate 0 "$scale" "$rep"
    for count in 1 2; do
      measure baseline "$count" "$scale" "$rep"
      measure candidate "$count" "$scale" "$rep"
    done
  done
done

python3 - "$out" <<'PY' >>"$out/report.md"
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

scanners = {
    "SpartanOuterUniskip": "CudaOuter",
    "OuterRemainder": "CudaOuter",
    "SpartanProductUniskip": "CudaProduct",
    "ProductRemainder": "CudaProduct",
    "RegistersClaimReduction": "CudaRegistersScanner",
    "InstructionClaimReduction": "CudaInstructionScanner",
    "SpartanShift": "CudaShiftScanner",
    "InstructionInput": "CudaInputScanner",
    "RamReadWriteChecking": "CudaRamReadWrite",
    "RamOutputCheck": "CudaOutputScanner",
    "RamRafEvaluation": "CudaRafScanner",
    "RamValCheck": "CudaValueScanner",
    "RegistersValEvaluation": "CudaValueScanner",
    "RamRaClaimReduction": "CudaRaScanner",
    "RegistersReadWriteChecking": "CudaRegisterScanner",
    "InstructionReadRaf": "CudaReadRaf",
    "BooleanityAddressPhase": "CudaHistogram",
    "Booleanity": "CudaBooleanityCycle",
    "BytecodeReadRafAddressPhase": "CudaBytecodeAddress",
    "BytecodeReadRafCycle": "CudaBytecodeCycle",
    "InstructionRaVirtualization": "CudaInstructionRa",
    "RamRaVirtualization": "CudaRamRaVirtualization",
    "IncClaimReduction": "CudaIncScanner",
    "HammingWeightClaimReduction": "CudaHistogram",
}

def sample(folder, side, count):
    summary = json.loads((folder / "summary.json").read_text())
    spans = summary["spans"]
    elapsed = defaultdict(int)
    elapsed["Full prover"] = summary["root"]["wall_time_ns"]
    stages = {stage["label"]: stage["wall_time_ns"] for stage in summary["stages"]}
    elapsed.update(stages)
    phases = ("::first_round_poly", "::prepare", "::prove_round", "::finish_rounds", "::output_claims")
    for label, span in spans.items():
        if label.endswith(phases):
            elapsed[label.rsplit("::", 1)[0]] += span["total_ns"]
    if count:
        upload = "cuda_witness_residency" if side == "baseline" else "ResidentTrace::upload"
        elapsed["Trace upload"] = spans[upload]["total_ns"]
        # Stage wall times and member totals each include any enclosed upload.
        stacks = defaultdict(list)
        for event in json.loads((folder / "trace.json").read_text()):
            stack = stacks[event.get("tid")]
            if event["ph"] == "B":
                stack.append(event)
            elif event["ph"] == "E":
                start = stack.pop()
                if start["name"] != upload:
                    continue
                duration = round((event["ts"] - start["ts"]) * 1000)
                for frame in reversed(stack):
                    parent = frame["name"]
                    if parent.endswith(phases):
                        elapsed[parent.rsplit("::", 1)[0]] -= duration
                        break
                for frame in reversed(stack):
                    parent = frame["name"]
                    if parent in stages:
                        elapsed[parent] -= duration
                        break
        if side == "candidate":
            for member, scanner in scanners.items():
                if not any(k["span"] == f"{member}::prepare" and scanner in k["kernel"]
                           and k["gang_size"] == count and not k.get("declined")
                           for k in summary["kernels"]):
                    raise ValueError(f"{folder} did not run {scanner} on {count} workers")
    for member in scanners:
        if not member.endswith("Uniskip") and f"{member}::output_claims" not in spans:
            raise ValueError(f"{folder} missing output claims for {member}")
        if elapsed[member] <= 0:
            raise ValueError(f"{folder} missing member {member}")
    elapsed["Spartan outer"] = elapsed["SpartanOuterUniskip"] + elapsed["OuterRemainder"]
    elapsed["Spartan product"] = elapsed["SpartanProductUniskip"] + elapsed["ProductRemainder"]
    return elapsed

for scale in (22, 24):
    columns = [("candidate", 0), ("baseline", 1), ("candidate", 1), ("baseline", 2), ("candidate", 2)]
    runs = [[sample(Path(sys.argv[1]) / f"{scale}-{side}-{n}-{r}", side, n)
             for r in (1, 2, 3)] for side, n in columns]
    print(f"\n### 2^{scale} cycles, median of three runs in ms\n")
    print("| Member | CPU | #1618 ×1 | Candidate ×1 | #1618 ×2 | Candidate ×2 |")
    print("|---|---:|---:|---:|---:|---:|")
    for key in sorted({name for column in runs for row in column for name in row}):
        cells = [f"{median(row[key] for row in column)/1e6:.3f}"
                 if all(key in row for row in column) else "—" for column in runs]
        print("|", key, "|", " | ".join(cells), "|")
    cpu, baseline, candidate = runs[:3]
    print("\n| Family ×1 | Faster than CPU | Δ vs #1618 (ms) | Δ / prover |")
    print("|---|---:|---:|---:|")
    for key in ("Spartan outer", "Spartan product", "RegistersClaimReduction", "InstructionClaimReduction", "SpartanShift", "InstructionInput", "RamReadWriteChecking", "RamOutputCheck", "RamRafEvaluation", "RegistersReadWriteChecking", "RamValCheck", "RamRaClaimReduction", "RegistersValEvaluation", "InstructionReadRaf", "BooleanityAddressPhase", "Booleanity", "BytecodeReadRafAddressPhase", "BytecodeReadRafCycle", "InstructionRaVirtualization", "RamRaVirtualization", "IncClaimReduction", "HammingWeightClaimReduction"):
        wins = sum(g[key] < c[key] for g, c in zip(candidate, cpu))
        delta = median(g[key] for g in candidate) - median(b[key] for b in baseline)
        total = median(g["Full prover"] for g in candidate)
        print(f"| {key} | {wins}/3 | {delta / 1e6:+.3f} | {delta / total:+.3%} |")
PY
cat "$out/report.md"
echo "Campaign artifacts in $out" >&2
