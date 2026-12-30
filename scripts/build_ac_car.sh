#!/usr/bin/env bash
# Build the simulator's copy of the Assetto Corsa SF70H from your own game data. Needed to drive any setup (searches and
# re-drives), not for paper/reproduce.py. The data is the unpacked data folder of content/cars/ks_ferrari_sf70h; point
# RLSETUP_F1MODELL to it (default: data/F1MODELL in this repository). Nothing built here may be published (.gitignore).
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
PYTHONPATH=$OCD_FIRST_LAP_DIR python scripts/ac_build_replica_v2.py --folder "$RLSETUP_F1MODELL"
mkdir -p cross_driver/driver_d/data/ac
cp data/ac/replica_f1modell_v2.json cross_driver/driver_d/data/ac/
