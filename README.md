# Cross-Driver Transfer in Reinforcement Learning for Race Car Setup Optimization

Code, search records and reproduction scripts for the paper by Ibrahim Khaled, Jad Al Lakkis and Naseem Daher
(American University of Beirut).

An RL setup agent learns which setups a driver can drive, and how fast, from other drivers' laps. It uses that knowledge
to search setups for a new or returning driver in the Open Car Dynamics (OCD) simulator. The selected setups are then
tested in Assetto Corsa (AC).

## Check the paper without the simulator

No simulator or game is needed. With Python 3.12 (the install takes a few minutes; the checks about 10 s):

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements-lock.txt
.venv/bin/python paper/reproduce.py      # recomputes 336 numbers of the paper from the records; exit 0 = all match
.venv/bin/python paper/figures.py        # redraws Figs. 2-4 into paper/figures/
```

Add `--verbose` to print every number next to the paper's value.

## Reproduction levels

| Level | What it checks | Needs | Command |
|---|---|---|---|
| 1 | Every number and figure, from the saved records | Python | `paper/reproduce.py`, `paper/figures.py` |
| 2 | Saved setups give the same lap times when driven again | simulator + your AC car data | `paper/redrive.py`, `cross_driver/runs/r6b_frozen_critic_29dec/scripts/repro_check.py` |
| 3 | Whole searches, run again | same as level 2 | the commands in [Running the experiments](#running-the-experiments) |

Driven on the same kind of machine (Apple silicon), the labels are bit-identical. On other hardware a lap time can
differ by tens of milliseconds (paper, Sec. VI-H).

## Setup for levels 2 and 3

```bash
./scripts/fetch_deps.sh        # clones style-rl (Drivers A-C) and ocd_first_lap, builds the simulator, creates .venv
RLSETUP_F1MODELL=/path/to/ks_ferrari_sf70h/data ./scripts/build_ac_car.sh
source scripts/env.sh          # in every new shell
```

- **Platform.** `fetch_deps.sh` uses Homebrew on macOS. On macOS 27 with Command Line Tools, build with
  `SDKROOT=/Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk ./scripts/fetch_deps.sh`.
- **The AC car.** The simulated car is built from Assetto Corsa's Ferrari SF70H data, which we cannot distribute. Unpack
  `content/cars/ks_ferrari_sf70h/data.acd` from your own copy of the game (for example with Content Manager) and pass that
  folder as `RLSETUP_F1MODELL`. Everything built from it stays local (`.gitignore`).

## Running the experiments

Run from `cross_driver/` after `source ../scripts/env.sh`. `CKPT` is a driver's policy in `external/style-rl/agents/monza_v3/`.

| Paper section | Experiment | Command (one search) |
|---|---|---|
| VI-B | Driver D, our agent | `python scripts/r6b_rl.py run --repeat K` (K = 0-9) |
| VI-B | Driver D, without transfer | `python scripts/r6b_rl_nt.py run --repeat K` |
| VI-B | Driver D, TuRBO-T | `python scripts/r6b_xfer_turbo.py run --repeat K` |
| VI-B | Driver D, frozen critic | `python runs/r6b_frozen_critic_29dec/scripts/fc_campaign.py` |
| VI-C | Drivers A-C from prior bests, our agent | `python scripts/c7.py scripts/critic_search.py run --driver D --base CKPT --variant critic_ppo_history_obj_rank --repeat S --session S --budget 49` |
| VI-C | ... TuRBO-T | `python scripts/c7.py scripts/turbo_transfer.py run --driver D --base CKPT --repeat S --session S --budget 49` |
| VI-C | ... CMA-ES, TuRBO | `scripts/baseline_search.py run --variant cma ...`, `scripts/turbo_restart.py run ...` (same flags) |
| VI-C | Stage-2 statistics | `DCSRL_LABEL_RULE=clean7 python scripts/stage2_analysis.py`, then `scripts/stage2_turbo_t.py` |
| VI-D | Original car: earlier agent, local policy, TuRBO, TuRBO-T | `scripts/critic_search.py --variant critic_ppo`, `scripts/policy_search.py --variant reg`, `scripts/turbo_restart.py` / `turbo_long.py`, `scripts/v2_xfer_turbo.py run --driver D --repeat K` |
| VI-A | Table II, best setups driven by all drivers | `python scripts/cross_eval.py --drivers attacker_v3=CKPT ...` |

Every script has `--help`; most also have `check`, `status` or `verify` commands that run without driving.

## Where things are

```
paper/                 reproduce.py, figures.py, redrive.py; data/ holds the compact tables (see data/README.md)
cross_driver/
  dcsrl/               the method and the search problem
    critic_search.py     our agent: critic ensemble on source drivers, policy pre-training, critic-ranked trials, PPO updates
    ocd_critic.py        the critic (P(valid), gain over default), five members
    turbo_transfer.py    TuRBO-T: TuRBO whose first trust region also holds the other drivers' laps
    baselines.py         CMA-ES and other black-box baselines
    problem.py           setup space, feasibility gate, shared start batch
    jobs.py, r6b_job.py  one evaluation of a setup by a driver (Drivers A-C, Driver D) and its clean-lap label
    stage2_stats.py      pre-registered statistics of the Drivers A-C sessions
    car_v3/              the revised car: AC powertrain, aerodynamics and tyre force in OCD
    ac/                  running the drivers in Assetto Corsa
  scripts/             one script per experiment (table above); build_road_v3.py and fit_ac_tyre_mf.py build the car files
  direct_ac/           direct search in AC: proposals, AC setup files, labels, analysis
  configs/             car configs, road profiles, tyre fit; configs/drivers/ the driver definitions
  driver_d/            Driver D's own code, checkpoint and its car version (run as a subprocess)
  runs/                every search record of the paper
    search/<driver>/<car>/<protocol>/<run>/   state.json (all trials and labels), meta.json (configuration)
    v3/relabel_clean7/        labels of Drivers A-C under the clean-lap rule
    v3/b1_adapter/            Driver A sessions 9-11 (second machine) and the stage-2 analysis outputs
    r6b_frozen_critic_29dec/  frozen-critic ablation for Driver D
    ac_h2h_28dec/             direct AC search: picks, labels, results
rlsetup/               the setup space (ac/knobs.py), the AC car translation (ac/) and TuRBO / GP code (a3/)
scripts/               fetch_deps.sh, build_ac_car.sh, env.sh, ac_build_replica_v2.py
```

## Changes from the research code

The code is the code that produced the results. For this release:
- machine-specific paths are now read from `scripts/env.sh`;
- git-commit checks are replaced by sha256 checks of the same files;
- Driver D's car version is bundled in `cross_driver/driver_d/car_v3_e75ea260/`.

## Related repositories and credits

- [ocd_first_lap](https://github.com/ibrahim-m-khaled/ocd_first_lap): our modified OCD simulator. Its branch
  [`sf70h-v3`](https://github.com/ibrahim-m-khaled/ocd_first_lap/tree/sf70h-v3/dcsrl/car_v3) holds the SF70H vehicle model.
- [style-rl](https://github.com/jad-lakkis/style-rl) by Jad Al Lakkis: Drivers A-C and the AC-derived Monza.
- Open Car Dynamics (TUM FTM, Apache-2.0) and the TUM racetrack database (LGPL-3.0).
- rustyAC, whose tyre model is ported in `car_v3/ac_sctm.py`.
- [F1DB](https://github.com/f1db/f1db) (CC BY 4.0), the Formula One lap data in Sec. I.

Assetto Corsa is a product of Kunos Simulazioni. No game file is included here.

## Licence

The [Research-Only License](LICENSE) covers the authors’ own code and data. Commercial use requires prior written permission.
It incorporates the [No Claude exclusion from Section 2 of MITNC-1.0](https://github.com/the-shop/mitnc/blob/v1.0/LICENSE) verbatim.
Third-party components retain their own licences.

The SCTM tyre model in `ac_sctm.py` is a Python port of [rustyAC physics](https://github.com/thesupersupersigma/rustyAC/blob/e29dd8a/crates/rustyac-physics/src/tyre/sctm.rs)
(copyright 2026 thesupersupersigma). Its [GPL-3.0-or-later terms](https://github.com/thesupersupersigma/rustyAC/blob/e29dd8a/LICENSING.md) take precedence for covered material.
