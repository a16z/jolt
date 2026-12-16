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
  echo "- PR #1618 \`$baseline\` with jac_add and jac_double forced inline for sm_120"
  awk '/^model name/ { sub(/^[^:]*:[[:space:]]*/, ""); print "- CPU " $0; exit }' /proc/cpuinfo
  nvidia-smi --query-gpu=index,name,driver_version --format=csv,noheader | sed 's/^/- GPU /'
  nvcc --version | sed -n 's/^Cuda compilation tools, /- nvcc /p'
} >"$out/report.md"
git worktree add --detach "$scratch/candidate" "$candidate"
git worktree add --detach "$scratch/baseline" "$baseline"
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

def sample(folder, side, count):
    summary = json.loads((folder / "summary.json").read_text())
    spans = summary["spans"]
    elapsed = defaultdict(int)
    phases = ("::prepare", "::prove_round", "::finish_rounds", "::output_claims")
    for label, span in spans.items():
        if label.endswith(phases):
            elapsed[label.rsplit("::", 1)[0]] += span["total_ns"]
    if count:
        upload = "cuda_witness_residency" if side == "baseline" else "ResidentTrace::upload"
        elapsed["Trace upload"] = spans[upload]["total_ns"]
        # Only charge an upload back to a member if that member enclosed it.
        stacks = defaultdict(list)
        for event in json.loads((folder / "trace.json").read_text()):
            stack = stacks[event.get("tid")]
            if event["ph"] == "B":
                stack.append(event)
            elif event["ph"] == "E":
                first = stack.pop()
                if first["name"] == upload:
                    for parent in reversed(stack):
                        if parent["name"].endswith(phases):
                            elapsed[parent["name"].rsplit("::", 1)[0]] -= round(
                                (event["ts"] - first["ts"]) * 1000
                            )
                            break
        if side == "candidate":
            assert any(k["span"] == "RegistersClaimReduction::prepare" and
                       "CudaRegistersScanner" in k["kernel"] for k in summary["kernels"])
    assert elapsed["RegistersClaimReduction"] > 0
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
PY
cat "$out/report.md"
echo "Campaign artifacts in $out" >&2
