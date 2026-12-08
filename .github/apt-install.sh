#!/usr/bin/env bash
# apt-get install for CI: retries downloads, and gives up on a hung attempt after 4 minutes and tries again
# (runners have occasionally stalled on Ubuntu's package servers).
set -u
for attempt in 1 2 3; do
  if timeout 240 sudo apt-get -o Acquire::Retries=3 -o Acquire::http::Timeout=30 update -q \
     && timeout 240 sudo apt-get -o Acquire::Retries=3 -o Acquire::http::Timeout=30 install -y -q --no-install-recommends "$@"; then
    exit 0
  fi
  echo "apt-get attempt $attempt failed or stalled; retrying" >&2
  sleep 10
done
exit 1
