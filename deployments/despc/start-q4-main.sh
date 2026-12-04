#!/bin/sh
set -eu
cd /home/despc/sources/Strata
sudo -n prlimit --pid "$$" --memlock=42949672960:42949672960
exec python3 terminal/serve/server.py --engine strata \
  --config /mnt/data/strata/strata-four-gpus-v3.1.json --host 0.0.0.0 --port 8080 "$@"
