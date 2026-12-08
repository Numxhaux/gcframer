#!/usr/bin/env bash
# Blender VERSION (e.g. 4.2.23) for CI, into ~/blender, unless actions/cache already restored it there.
# Tries blender.org and two mirrors, each with retries, and stops with a clear error if none works.
set -euo pipefail
version="$1"
series="${version%.*}"
file="blender-$version-linux-x64.tar.xz"
dir="$HOME/blender"
if [ ! -x "$dir/blender" ]; then
  mkdir -p "$dir"
  ok=""
  for base in https://download.blender.org/release https://mirrors.ocf.berkeley.edu/blender/release \
              https://mirror.clarkson.edu/blender/release; do
    if curl -sfL --retry 3 --retry-all-errors --max-time 600 "$base/Blender$series/$file" -o "/tmp/$file"; then
      ok="$base"
      break
    fi
    echo "download from $base failed; trying the next source" >&2
  done
  [ -n "$ok" ] || { echo "could not download $file from any source" >&2; exit 1; }
  tar -xJf "/tmp/$file" -C "$dir" --strip-components=1
  rm -f "/tmp/$file"
  echo "downloaded $file from $ok"
fi
"$dir/blender" --version 2>/dev/null | head -1 || true      # may need system libraries first (next step)
