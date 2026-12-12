#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Build this checkout's Plan inside an isolated ops-transformer source tree.
set -euo pipefail
unset CDPATH

die() { printf 'sparse_kv_plan: %s\n' "$*" >&2; exit 1; }

readonly base=6996a6d90c0a3c97a45d78da91f20ae14ee48bc0
plan=$(dirname "$(realpath -e -- "${BASH_SOURCE[0]}")")
ops=
out=
prepare=0
wheel=0
while (($#)); do
    case $1 in
        --ops-root|--output)
            [[ -n ${2:-} && $2 != --* ]] || die "missing directory after $1"
            if [[ $1 == --ops-root ]]; then ops=$2; else out=$2; fi
            shift 2 ;;
        --prepare-only) prepare=1; shift ;;
        --with-wheel) wheel=1; shift ;;
        -h|--help)
            cat <<'HELP'
Usage: bash build.sh --ops-root PATH [--output DIR] [--prepare-only | --with-wheel]
  --ops-root PATH  Local ops-transformer Git checkout containing 6996a6d90
  --output DIR     Empty or new directory (default: a new temporary directory)
  --prepare-only   Prepare src/ and source hashes without CANN
  --with-wheel     Build the Plan-only PyTorch wheel in addition to the .run
Set JOBS to limit build parallelism (default: 8). Packages go to DIR/artifacts/.
HELP
            exit 0 ;;
        *) die "unknown argument: $1" ;;
    esac
done
[[ -n $ops ]] || die '--ops-root is required'
((prepare + wheel < 2)) || die '--prepare-only and --with-wheel are mutually exclusive'
ops=$(realpath -e -- "$ops")
[[ -e $ops/.git ]] || die "not a Git checkout: $ops"
# Pin the actual objects, ignoring local replace refs, LFS downloads and uncommitted files.
upstream() {
    GIT_NO_LAZY_FETCH=1 GIT_LFS_SKIP_SMUDGE=1 git --no-replace-objects -C "$ops" "$@"
}
upstream cat-file -e "$base^{commit}" || die "ops-transformer commit $base is missing"
if [[ -z $out ]]; then out=$(mktemp -d); fi
[[ ! -L $out ]] || die '--output must not be a symlink'
out=$(realpath -m -- "$out")
case "$out/" in "$ops/"*|"$plan/"*) die '--output must be outside the source directories' ;; esac
# Upstream build.sh uses unquoted paths for its build directory cleanup.
if ((!prepare)); then
    [[ $out != *[[:space:]*?\[]* ]] || die 'CANN requires an output path without whitespace or glob characters'
    [[ ${JOBS:-8} =~ ^[1-9][0-9]*$ ]] || die 'JOBS must be a positive integer'
    if ((wheel)); then python3 -c 'import build' || die '--with-wheel requires the Python build package'; fi
fi
mkdir -p -- "$out"
contents=$(find "$out" -mindepth 1 -maxdepth 1 -print -quit)
[[ -z $contents ]] || die "output directory is not empty: $out"
mkdir -m 700 "$out/src"
printf 'Build directory: %s\n' "$out"

# This pinned tree contains only regular files. Reject links before unpacking.
upstream ls-tree -r "$base" | awk '$1 != "100644" && $1 != "100755" {exit 1}' ||
    die 'unsupported file type in upstream snapshot'
upstream archive --format=tar "$base" -- . ':(exclude)attention/sparse_kv_plan' |
    tar -x --no-same-owner --no-same-permissions -C "$out/src"
dst=$out/src/attention/sparse_kv_plan
mkdir "$dst"
(
    cd "$plan"
    # Include local changes but never package build trees, Python caches or other operators.
    files=(LICENSE CMakeLists.txt op_host/CMakeLists.txt op_host/*.cpp op_kernel/*.{cpp,h}
           torch_extension/*.py torch_extension/csrc/*.cpp tests/*.{cpp,py})
    for f in "${files[@]}"; do
        [[ -f $f && $(realpath -e -- "$f") == "$plan/$f" ]] || die "missing or linked source: $f"
    done
    cp --parents -- "${files[@]}" "$dst/"
    head=$(git rev-parse HEAD 2>/dev/null || echo unversioned)
    printf 'ops_transformer=%s\nplan_checkout_head=%s\nplan_source=working_tree\n' "$base" "$head" > "$out/source.txt"
)
cd "$out/src"
find build.sh CMakeLists.txt torch_extension/setup.py attention/sparse_kv_plan -type f -print0 |
    LC_ALL=C sort -z | xargs -0 sha256sum > "$out/SOURCES.sha256"
printf 'Prepared sources: %s/src (verify with sha256sum -c ../SOURCES.sha256 from src/)\n' "$out"
if ((prepare)); then exit 0; fi

mkdir "$out/artifacts"
save_package() {
    [[ $# == 1 && -s $1 && ! -L $1 ]] || die "expected one non-empty package, found: $*"
    cp -- "$1" "$out/artifacts/"
    printf 'Built %s/artifacts/%s\n' "$out" "${1##*/}"
}
args=(--soc=ascend950 --ops=sparse_kv_plan --vendor_name=sparsekvplan)
bash build.sh --pkg "${args[@]}" -j"${JOBS:-8}"
save_package build_out/cann-ops-transformer-sparsekvplan*.run
if ((wheel)); then
    bash build.sh --torch_extension "${args[@]}"
    save_package build_out/cann_ops_transformer_sparsekvplan-*.whl
fi
cd "$out/artifacts"
sha256sum -- * > ../ARTIFACTS.sha256
