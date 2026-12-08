#!/usr/bin/env bash
# ffmpeg for CI: a static build (BtbN/FFmpeg-Builds, release 8.1 series, GPL: libx264 included) from GitHub, which
# runners reach quickly, instead of Ubuntu's package mirrors, which are sometimes slow enough to stall a job.
# ~/ffmpeg is cached between runs by actions/cache.
set -euo pipefail
dir="$HOME/ffmpeg"
url="https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-n8.1-latest-linux64-gpl-8.1.tar.xz"
if [ ! -x "$dir/bin/ffmpeg" ]; then
  mkdir -p "$dir"
  if ! (curl -sfL --retry 3 --retry-all-errors --max-time 300 "$url" -o /tmp/ffmpeg.tar.xz \
        && tar -xJf /tmp/ffmpeg.tar.xz -C "$dir" --strip-components=1); then
    echo "the static ffmpeg build is unavailable; installing Ubuntu's package instead" >&2
    rm -rf "$dir"
    "$(dirname "$0")/apt-install.sh" ffmpeg
    ffmpeg -hide_banner -version | head -1
    exit 0
  fi
  rm -f /tmp/ffmpeg.tar.xz
fi
echo "$dir/bin" >> "$GITHUB_PATH"
"$dir/bin/ffmpeg" -hide_banner -version | head -1
