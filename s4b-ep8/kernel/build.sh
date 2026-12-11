#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
output=${1:-"$root/mega-rebuilt.so"}
"${HIPCC:-/opt/dtk/bin/hipcc}" --offload-arch=gfx936 -O3 -std=c++17 -shared -fPIC \
    -x hip "$root/mega.hip" -o "$output"
sha256sum -- "$output"
