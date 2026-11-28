#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-2.0-only
#
# Cache the pinned NVIDIA build inputs as an OCI artifact on GHCR.
#
#   scripts/inputs.sh fetch  <manifest> <dir>   download from the original URLs and verify (no registry)
#   scripts/inputs.sh verify <manifest> <dir>   verify files already in <dir>
#   scripts/inputs.sh fill   <manifest>         push to GHCR if absent, then pull back and verify
#   scripts/inputs.sh check  <manifest>         pull from GHCR and verify (the weekly job)
#
# Every file is checked against its pinned SHA-256, and for packages also the
# files inside that the build extracts. A tag that exists with different
# content is never overwritten.
set -euo pipefail

REGISTRY=${REGISTRY:-ghcr.io/shinsenkyo-net}
SOURCE_REPO=${SOURCE_REPO:-https://github.com/shinsenkyo-net/talos-gpu-unlock}
ARTIFACT_TYPE=application/vnd.shinsenkyo.gpu-unlock.inputs.v1

die() { echo "error: $*" >&2; exit 1; }
sha256() { if command -v sha256sum >/dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1; }

[ $# -ge 2 ] || die "usage: $0 fetch|verify|fill|check <manifest> [dir]"
mode=$1 manifest=$2 dir=${3:-}
[ -f "$manifest" ] || die "no manifest: $manifest"
ref="$REGISTRY/$(jq -r .name "$manifest"):$(jq -r .tag "$manifest")"

count() { jq '.files | length' "$manifest"; }
field() { jq -r ".files[$1].$2 // empty" "$manifest"; }

verify_dir() {
  local d=$1 i n f want got c path
  n=$(count)
  for ((i = 0; i < n; i++)); do
    f=$(field "$i" name) want=$(field "$i" sha256)
    [ -f "$d/$f" ] && [ ! -L "$d/$f" ] || die "missing: $f"
    got=$(sha256 "$d/$f")
    [ "$got" = "$want" ] || die "$f: sha256 $got, want $want"
    echo "ok  $f"
    c=$(jq ".files[$i].contains // [] | length" "$manifest")
    for ((j = 0; j < c; j++)); do
      path=$(jq -r ".files[$i].contains[$j].path" "$manifest")
      want=$(jq -r ".files[$i].contains[$j].sha256" "$manifest")
      got=$(tar -xOf "$d/$f" "$path" | { if command -v sha256sum >/dev/null; then sha256sum; else shasum -a 256; fi; } | cut -d' ' -f1)
      [ "$got" = "$want" ] || die "$f:$path: sha256 $got, want $want"
      echo "ok  $f:$path"
    done
  done
}

fetch_dir() {
  local d=$1 i n f url sums tmp
  mkdir -p "$d"
  n=$(count)
  for ((i = 0; i < n; i++)); do
    f=$(field "$i" name) url=$(field "$i" url)
    [ -e "$d/$f" ] && die "$d/$f already exists; use an empty directory"
    echo "get $url"
    tmp=$(mktemp "$d/.download-XXXXXX")
    curl --proto '=https' --tlsv1.2 -fsSL --retry 3 --max-filesize 1073741824 -o "$tmp" "$url"
    mv "$tmp" "$d/$f"
    sums=$(field "$i" checksum_url)
    if [ -n "$sums" ]; then
      curl --proto '=https' --tlsv1.2 -fsSL "$sums" | grep -q "$(field "$i" sha256)" \
        || die "$f: publisher checksum ($sums) does not list the pinned sha256"
      echo "ok  $f matches publisher checksum"
    fi
  done
  verify_dir "$d"
}

# Layer digests of the tag on GHCR, sorted; empty if the tag does not exist.
remote_digests() {
  oras manifest fetch "$ref" 2>/dev/null | jq -r '.layers[].digest' | sort || true
}

pinned_digests() { jq -r '.files[].sha256 | "sha256:" + .' "$manifest" | sort; }

pull_verify() {
  local d; d=$(mktemp -d)
  oras pull "$ref" -o "$d"
  verify_dir "$d"
  rm -rf "$d"
  echo "verified $ref"
}

case $mode in
  fetch)  [ -n "$dir" ] || die "fetch needs a directory"; fetch_dir "$dir" ;;
  verify) [ -n "$dir" ] || die "verify needs a directory"; verify_dir "$dir" ;;
  check)  pull_verify ;;
  fill)
    have=$(remote_digests)
    if [ -n "$have" ]; then
      [ "$have" = "$(pinned_digests)" ] || die "$ref exists with different content; refusing to overwrite"
      echo "$ref already cached"
    else
      work=$(mktemp -d)
      fetch_dir "$work/files"
      ann=$work/annotations.json
      jq --arg src "$SOURCE_REPO" '
        {"$manifest": {
            "org.opencontainers.image.source": $src,
            "org.opencontainers.image.description": .description,
            "org.opencontainers.image.version": .tag}}
        + ([.files[] | {(.name): {"io.shinsenkyo.origin-url": .url, "org.opencontainers.image.licenses": .license}}] | add)
      ' "$manifest" > "$ann"
      args=()
      while read -r f; do args+=("$f:application/octet-stream"); done < <(jq -r '.files[].name' "$manifest")
      (cd "$work/files" && oras push "$ref" --artifact-type "$ARTIFACT_TYPE" --annotation-file "$ann" "${args[@]}")
      rm -rf "$work"
      [ "$(remote_digests)" = "$(pinned_digests)" ] || die "pushed layers do not match the pins"
    fi
    pull_verify
    ;;
  *) die "unknown mode: $mode" ;;
esac
