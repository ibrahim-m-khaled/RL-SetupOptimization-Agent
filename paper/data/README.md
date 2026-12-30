# Compact data behind the paper

`paper/reproduce.py` reads these tables and the search records under `cross_driver/runs/`. The tables are small extracts of
larger raw records that are not published: the simulator's per-lap job files (0.3 GB) and the Assetto Corsa (AC) drive
folders, which hold game telemetry. The two scripts in `paper/extract/` show exactly how the extracts were made.

| File | What it holds | Paper |
|---|---|---|
| `f1db_best_laps.csv` | Best lap of every driver in each practice session and qualifying, 2023 to round 17 of 2026 (80 weekends) | Sec. I |
| `model_original_vs_revised.csv` | Full-throttle acceleration and downforce error against AC, original and revised car: 14 setups, four speed bands | Sec. V-A |
| `model_straight.csv` | Acceleration and braking of the revised car against AC, by speed band | Sec. V-A |
| `model_corners.csv` | Speed at 2 m off the reference line at six corners, AC against the revised car | Sec. V-A |
| `car_v3_best_setups.json` | Drag, top speed and grip of each driver's default and best setup on the revised car | Sec. VI-A |
| `cross_v3.csv` | Lap time of each of Drivers A–C on the default and the 21 best setups of earlier searches (Table II) | Sec. VI-A |
| `v2_labels.csv` | Clean-lap label of every original-car setup driven by Drivers A–C | Sec. VI-D |
| `driver_d_policy0.csv` | Rear-wing offsets proposed at the same anchors with and without online policy updates (Driver D) | Sec. VI-B |
| `ac_mapping.csv` | Scale applied to a change below or above the default for the six mapped settings, revised car to AC | Sec. V-D |
| `ac_laps.csv` | Every AC start the paper uses: outcome, second-lap time, time stuck in neutral | Secs. VI-E, VI-F |
| `ac_direct_search.csv` | Each setup of the direct AC search: gain over default, clean, failed and lost starts, planned gain | Sec. VI-F |
| `ac_critic_weight.csv` | Retrospective critic refits with smaller weights on AC rows: predicted and measured mean gain | Sec. VI-F |

## Sources and derivation

- **F1DB** ([github.com/f1db/f1db](https://github.com/f1db/f1db), commit `4b631c2581`), licensed CC BY 4.0. Only the
  columns above were kept; sprint sessions are excluded.
- **Simulator labels** (`v2_labels.csv`, `cross_v3.csv`): `extract/sim_labels.py` applies the paper's clean-lap rule to
  the job results. A setup is valid if its standard lap is clean, every alternate start was recorded and at least seven of
  eight alternates are clean. Its label is the mean second-lap time of the clean alternates.
- **AC laps** (`ac_laps.csv`): `extract/ac_laps.py` keeps the last attempt of each start. Folders ending in `_rep1` or
  `_rep2` re-drive starts lost to a harness fault. `reproduce.py` treats more than 0.6 s in neutral above 5 m/s as a fault
  (lost), not a failure.
- **Model comparisons** (`model_*.csv`): summaries of matched AC and simulator runs of the same setups and manoeuvres.
- **`car_v3_best_setups.json`**: summary of the revised car's g-g envelopes for each driver's default and best setup.
- **`driver_d_policy0.csv`**: for each Driver D run and batch, the mean rear-wing offset (clicks) the logged policy proposed
  at its anchor (`logged_rw`), and the offset the pre-trained policy proposes at the same anchor without online updates
  (`policy0_rw`).
- **`ac_critic_weight.csv`**: the critic of the direct AC search refitted with the AC rows' weight as used (`ac_share` 1,
  570.7 per row), cut to a tenth and a hundredth, and at unit weight (`plain`). For each refit: the measured mean gain of
  the driven picks, the mean predicted gain of the eight picks it would select, and how many of them were driven.
- **`ac_direct_search.csv`**: read from the direct search's label files and picks. `reproduce.py` checks every gain
  against `ac_laps.csv`.

Every table holds derived numbers only: lap times, outcomes, errors and fitted scales. No game file, car data or telemetry
trace is included.
