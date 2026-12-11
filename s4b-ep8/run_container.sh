#!/usr/bin/env bash
set -euo pipefail

if (( $# < 4 )); then
    echo 'Usage: run_container.sh IMAGE SHARED_ROOT REPO_RELATIVE_PATH OUTPUT_NAME [run_suite.py options]' >&2
    exit 2
fi
image=$1
shared=$2
relative=$3
output=$4
shift 4
repo="/experiment/$relative"
binds=(--bind "$shared:/experiment")
for candidate in "${HYHAL_ROOT:-/opt/hyhal}" /usr/local/hyhal; do
    if [[ -d "$candidate" ]]; then
        binds+=(--bind "$candidate:/opt/hyhal:ro" --bind "$candidate:/usr/local/hyhal:ro")
        break
    fi
done
exec apptainer exec --rocm "${binds[@]}" "$image" bash -c '
    export LD_LIBRARY_PATH="/opt/hyhal/lib:/opt/hyhal/hsa/lib:/opt/dtk/.hyhal/rocm_smi/lib:/opt/dtk/.hyhal/hydm/lib:/opt/dtk/.hyhal/lib:/opt/dtk/.hyhal/lib64:/opt/dtk/lib:/opt/mpi/lib:${LD_LIBRARY_PATH:-}"
    exec /usr/bin/python3 -u "$@"
' bash "$repo/run_suite.py" \
    --dataset "$repo/cases" --index "$repo/case-index.json" \
    --library "$repo/kernel/mega.so" --output "$repo/$output" "$@"
