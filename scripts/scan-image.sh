#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-2.0-only
#
# Fail if an image tarball (docker save / OCI layout tar) contains local paths,
# keys or tokens, or any of the terms in $SCAN_TERMS (newline-separated, from a
# repository secret). The build runs this before every push.
#
#   scripts/scan-image.sh [--config-only] <image.tar>
#   scripts/scan-image.sh <directory> ...
#
# --config-only scans manifests, configs, labels and history but not layer
# contents (for the installer, whose only non-Sidero layer content is the
# extension, which is scanned in full when it is built).
# Directories are scanned as they are (for example the files a Dockerfile adds
# plus `docker image inspect` / `docker history` output).
set -euo pipefail

config_only=0
[ "${1:-}" = "--config-only" ] && { config_only=1; shift; }
[ $# -ge 1 ] || { echo "usage: $0 [--config-only] <image.tar> | <directory> ..." >&2; exit 2; }
[ -n "${SCAN_TERMS:-}" ] || { echo "scan: SCAN_TERMS is empty; refusing to pass an unscanned image" >&2; exit 1; }

work=$(mktemp -d); trap 'rm -rf "$work"' EXIT

if [ -d "$1" ]; then
  targets=("$@")
else
  mkdir "$work/img" "$work/fs"
  tar -xf "$1" -C "$work/img"

  # Every JSON document in the tarball: index, manifests, image configs.
  find "$work/img" -type f -size -4M | while read -r f; do
    head -c1 "$f" | grep -q '{' && cat "$f" && echo
  done > "$work/meta.txt"

  if [ $config_only = 0 ]; then
    # Layers: plain files in OCI blobs/ or docker-save layer.tar, possibly gzipped.
    find "$work/img" -type f -size +0 | while read -r f; do
      tar -tf "$f" >/dev/null 2>&1 && tar -xf "$f" -C "$work/fs" 2>/dev/null || true
    done
  fi

  targets=("$work/meta.txt")
  [ $config_only = 0 ] && targets+=("$work/fs")
fi

fail=0
while IFS= read -r t; do
  [ ${#t} -ge 4 ] || continue
  if grep -r -a -l -F -i -- "$t" "${targets[@]}" >/dev/null 2>&1; then
    echo "scan: a configured term (${#t} chars) appears in:" >&2
    grep -r -a -l -F -i -- "$t" "${targets[@]}" | sed "s#$work/##; s/^/    /" | head -10 >&2
    fail=1
  fi
done <<< "$SCAN_TERMS"

patterns=(
  '/Users/[A-Za-z0-9]'
  '/home/[a-z0-9]'
  '-----BEGIN [A-Z ]*PRIVATE KEY'
  'AGE-SECRET-KEY-1[0-9A-Z]{20}'
  'gh[pousr]_[A-Za-z0-9]{30}'
  'github_pat_[A-Za-z0-9_]{30}'
)
for p in "${patterns[@]}"; do
  if grep -r -a -l -E -- "$p" "${targets[@]}" >/dev/null 2>&1; then
    echo "scan: /$p/ matched in:" >&2
    grep -r -a -l -E -- "$p" "${targets[@]}" | sed "s#$work/##; s/^/    /" | head -10 >&2
    grep -r -a -h -o -E -- "$p[^[:space:]\"]{0,40}" "${targets[@]}" | sort -u | head -5 | sed 's/^/      /' >&2
    fail=1
  fi
done

[ $fail = 0 ] || { echo "scan: FAILED, not pushing" >&2; exit 1; }
echo "scan: clean ($(find "${targets[@]}" -type f | wc -l) files$([ $config_only = 1 ] && echo ', config only'))"
