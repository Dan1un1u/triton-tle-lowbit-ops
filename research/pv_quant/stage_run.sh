#!/usr/bin/env bash
# Run from any directory. Use site configuration when available.
set -euo pipefail
umask 077
here=$(cd -- "$(dirname -- "$0")" && pwd)
for sdk in "${COREX_HOME:-}" /usr/local/corex /usr/local/corex-4.5.0; do
    if [[ -n $sdk && -x $sdk/bin/ixsmi && -r $sdk/lib64/libixml.so ]]; then
        export PATH="$sdk/bin:$PATH" LD_LIBRARY_PATH="$sdk/lib64:$sdk/lib:${LD_LIBRARY_PATH:-}"
        break
    fi
done
exec python3 -B "$here/handoff.py" "$@"
