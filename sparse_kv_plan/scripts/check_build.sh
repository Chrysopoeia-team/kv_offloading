#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# CPU-only check of the isolated source tree, using the same Git checkout as build.sh.
set -euo pipefail
unset CDPATH
ops=$(realpath -e -- "${1:?usage: bash scripts/check_build.sh /path/to/ops-transformer}")
plan=$(dirname "$(dirname "$(realpath -e -- "${BASH_SOURCE[0]}")")")
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT

# Distinguish the local checkout from the upstream operator, even if their sources match.
mkdir "$work/local"
cd "$plan"
cp --parents build.sh LICENSE CMakeLists.txt op_host/CMakeLists.txt op_host/*.cpp op_kernel/*.{cpp,h} \
    torch_extension/*.py torch_extension/csrc/*.cpp tests/*.{cpp,py} "$work/local/"
cd "$work/local"
echo '// local marker' >> op_kernel/sparse_kv_plan.cpp
touch op_kernel/stale.o
out="$work/prepared tree"
mkdir "$out"
prepare=(bash build.sh --ops-root "$ops" --prepare-only)
"${prepare[@]}" --output "$out"
dst=$out/src/attention/sparse_kv_plan
for f in CMakeLists.txt op_host/*.cpp op_kernel/*.{h,cpp} torch_extension/*.py torch_extension/csrc/*.cpp tests/*.{cpp,py}; do
    cmp "$f" "$dst/$f"
done
[[ ! -e $out/src/.git && ! -e $dst/op_kernel/stale.o && ! -e $dst/tests/compare_wide_hot.py ]]
(
    cd "$out/src"
    sha256sum --quiet -c ../SOURCES.sha256
)

reject() {
    if "${prepare[@]}" "$@" > "$work/rejected.log" 2>&1; then
        echo "Unexpected success: $*" >&2
        exit 1
    fi
}
reject --output "$out"
reject --output "$ops"
reject --output "$work/local"
reject --with-wheel --output "$work/wheel"
ln -s "$out" "$work/alias"
reject --output "$work/alias"
ln -s "$work/local/LICENSE" op_kernel/unexpected.h
reject --output "$work/linked"
cmp op_kernel/sparse_kv_plan.cpp "$dst/op_kernel/sparse_kv_plan.cpp"
echo 'Isolated source preparation checks passed.'
