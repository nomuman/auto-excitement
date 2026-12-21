#!/usr/bin/env bash
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
root="${VIEWER_ROOT:-$(cd "$here/.." && pwd)}"
tribe="${VIEWER_TRIBE_SRC:-$root/tribev2-src}"

if [[ ! -d "$tribe/tribev2" ]]; then
  echo "TRIBEv2 sources not found. Clone tribev2-src or set VIEWER_TRIBE_SRC." >&2
  exit 1
fi

packages="$(python - <<'PY'
from importlib.util import find_spec
from pathlib import Path
import sys

module = find_spec("neuralset")
if not module or not module.origin:
    sys.exit("Install requirements-model.txt in the viewer environment first.")
directory = Path(module.origin).resolve().parent.parent
if sys.prefix == sys.base_prefix or not directory.is_relative_to(Path(sys.prefix).resolve()):
    sys.exit("Activate the viewer virtual environment before patching neuralset.")
print(directory)
PY
)"

check_patch() {
  local target="$1" file="$2"
  if patch -p1 -f --silent --dry-run -d "$target" < "$file" >/dev/null 2>&1; then
    echo apply
  elif patch -p1 -R -f --silent --dry-run -d "$target" < "$file" >/dev/null 2>&1; then
    echo skip
  else
    echo "Cannot apply ${file##*/}. Check the installed version." >&2
    return 1
  fi
}

tribe_action="$(check_patch "$tribe" "$here/tribev2.patch")"
neural_action="$(check_patch "$packages" "$here/neuralset.patch")"
if [[ "$tribe_action" == apply ]]; then
  patch -p1 -f -d "$tribe" < "$here/tribev2.patch"
fi
if [[ "$neural_action" == apply ]]; then
  patch -p1 -f -d "$packages" < "$here/neuralset.patch"
fi
echo "Japanese support is ready."
