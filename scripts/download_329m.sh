#!/usr/bin/env bash
# Use a release download or an existing directory of all five parts (first argument).
set -euo pipefail
base="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
dir="${WEIGHT_DIR:-$base/weights/schur_329m}"
name=vitb_39blk_329m.pt
sha=e87ab3fae3aff4f9070d3291db4d0915a1a17462bf0b756ba5962f1b0e00b786
mkdir -p "$dir"
dir="$(cd "$dir" && pwd)"
if [[ -e "$dir/$name" ]]; then
    (cd "$dir"; echo "$sha  $name" | sha256sum -c -)
    exit 0
fi
tmp="$(mktemp -d "$dir/.download-XXXXXX")"
trap 'rm -rf -- "$tmp"' EXIT
if [[ $# == 0 ]]; then
    gh release download schur-vitb-329m-weights-v1 -R Calm-tech-hub/ABot-Acceleration -D "$tmp"
    parts="$tmp"
else
    parts="$(cd "$1" && pwd)"
fi
(
    cd "$parts"
    cmp schur_329m_arch.json "$base/configs/schur_329m_arch.json"
    # Check the individual parts before assembling. Check the final hash against the code as well.
    grep -E '  (schur_329m_arch.json|vitb_39blk_329m.pt.parta[a-e])$' SHA256SUMS.txt | sha256sum -c -
    cat "$name".parta{a,b,c,d,e} > "$tmp/$name"
)
(cd "$tmp"; echo "$sha  $name" | sha256sum -c -)
mv -n "$tmp/$name" "$dir/$name"
echo "Verified $dir/$name"
