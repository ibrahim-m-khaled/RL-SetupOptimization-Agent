# Environment of the searches and re-drives. Use:  source scripts/env.sh   (after scripts/fetch_deps.sh)
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]:-${(%):-%x}}")/.." && pwd)
X=$ROOT/cross_driver/external
export OCD_FIRST_LAP_DIR=$X/ocd_first_lap             # the built simulator (ocd_lap + ocd_native)
export STYLE_RL_DIR=$X/style-rl                       # Drivers A-C
export RLSETUP_ACCAR_DIR=$X/ocd_first_lap/ac_sf70h_car  # converter of the AC car data (accar)
export RLSETUP_OCD_DIR=$X/ocd_first_lap               # simulator for Driver D
export A2_OCD_F1_WORKTREE=$X/ocd_first_lap
export RLSETUP_REPO=$ROOT/cross_driver/driver_d       # Driver D's own code, run as a subprocess with .venv
export RLSETUP_F1MODELL=${RLSETUP_F1MODELL:-$ROOT/data/F1MODELL}   # your Assetto Corsa car data folder (README, 'The AC car')
source "$ROOT/.venv/bin/activate"
