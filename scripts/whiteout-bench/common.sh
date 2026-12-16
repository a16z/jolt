# Paths and helpers shared by the Whiteout benchmark scripts. Source it; do not run it.
#   WB_OUT  output directory (default: <jolt>/target/whiteout-bench). Binaries go to
#           $WB_OUT/bin, schedule bundles to $WB_OUT/prep, logs to $WB_OUT/results.
WB_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
JOLT=$(cd "$WB_DIR/../.." && pwd)
WB_OUT=${WB_OUT:-$JOLT/target/whiteout-bench}
BIN=$WB_OUT/bin
mkdir -p "$BIN"
# Guest builds call the `jolt` CLI on PATH. An older installed CLI fails to link
# the guest, so the CLI built by build.sh comes first.
export PATH="$BIN:$PATH" PAGER=cat

load() {
  if [ -r /proc/loadavg ]; then cut -d' ' -f1 /proc/loadavg
  else sysctl -n vm.loadavg | tr -d '{}' | awk '{print $1}'; fi
}
# quiet SECONDS MAX: wait up to SECONDS for the one-minute load to drop below MAX.
quiet() {
  local t=0
  while [ "$t" -lt "$1" ]; do
    awk -v l="$(load)" -v m="$2" 'BEGIN{exit !(l<m)}' && return 0
    sleep 20; t=$((t + 20))
  done
}
