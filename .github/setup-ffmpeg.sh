#!/usr/bin/env bash
# ffmpeg for CI: a static build (BtbN/FFmpeg-Builds, release 8.1 series, GPL: libx264 included) from GitHub, which
# runners reach quickly, instead of Ubuntu's package mirrors, which are sometimes slow enough to stall a job.
# ~/ffmpeg is cached between runs by actions/cache.
set -euo pipefail
dir="$HOME/ffmpeg"
url="https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-n8.1-latest-linux64-gpl-8.1.tar.xz"
if [ ! -x "$dir/bin/ffmpeg" ]; then
  mkdir -p "$dir"
  curl -sfL --retry 3 --max-time 300 "$url" | tar -xJ -C "$dir" --strip-components=1
fi
echo "$dir/bin" >> "$GITHUB_PATH"
"$dir/bin/ffmpeg" -hide_banner -version | head -1
