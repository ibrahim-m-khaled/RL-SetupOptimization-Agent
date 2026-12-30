#!/usr/bin/env bash
# Set up what the searches and re-drives need (paper/reproduce.py needs none of it). macOS (Homebrew) or Linux with the
# packages of ocd_first_lap/scripts/bootstrap.sh. Run once from anywhere:  ./scripts/fetch_deps.sh
#   1. clone style-rl (Drivers A-C) at the commit used and the OCD simulator into cross_driver/external/
#   2. build the simulator (ocd_first_lap/scripts/bootstrap.sh + build.sh) and run its smoke test
#   3. create .venv with the locked packages; Driver D uses the same environment
#   4. copy style-rl's Monza (Assetto Corsa-derived) to where Driver D's code reads it, checking its sha256
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$PWD
X=cross_driver/external
OCD_URL=${OCD_URL:-https://github.com/ibrahim-m-khaled/ocd_first_lap.git}
STYLE_URL=${STYLE_URL:-https://github.com/jad-lakkis/style-rl.git}
STYLE_COMMIT=ba48d66e2ec0927203d02010663dd2fc1aa411c7     # branch smooth-controls
MONZA_SHA=d3313c26f948be7e6913bef69b48bd4654972085915c268a501be489447ae236

mkdir -p $X
[ -d $X/style-rl/.git ] || git clone -q "$STYLE_URL" $X/style-rl
git -C $X/style-rl checkout -q $STYLE_COMMIT
[ -d $X/ocd_first_lap/.git ] || git clone -q "$OCD_URL" $X/ocd_first_lap
(cd $X/ocd_first_lap && ./scripts/bootstrap.sh && ./scripts/build.sh && .venv/bin/python first_lap.py --smoke)

PY=${PYTHON:-$(command -v brew >/dev/null && echo "$(brew --prefix python@3.12)/bin/python3.12" || command -v python3.12)}
[ -x .venv/bin/python ] || "$PY" -m venv .venv
.venv/bin/python -m pip install -q -r requirements-lock.txt
ln -sfn ../../.venv cross_driver/driver_d/.venv

mkdir -p cross_driver/driver_d/data/tracks
cp $X/style-rl/data/tracks/monza_geometry.csv cross_driver/driver_d/data/tracks/monza_ac_geometry.csv
echo "$MONZA_SHA  cross_driver/driver_d/data/tracks/monza_ac_geometry.csv" | shasum -a 256 -c -
echo "done. Next: source scripts/env.sh; the AC car needs your own Assetto Corsa data (README, 'The AC car')."
