# B1: Attacker s9-s11 adapter and the 12-session sensitivity analysis (specification, 24 Dec 2026)

Status: written before any Real-A or Wide stage-2 search started (the PC starts them after the Attacker AC drives, about 11:00
on 25 Dec at the earliest). Frozen by FREEZE_B1.json (sha256 of this file, the adapter and its tests, and the frozen analysis
files). The adapter refuses to run if any of those hashes has changed.

## 1. Why

Attacker sessions s9, s10 and s11 of stage 2 ran on the PC instead of the Mac (departure c; Ibrahim's override, 24 Dec 16:28).
Labels belong to the machine that drove them. So each of these sessions was first driven again on the PC: its 48 history setups,
rule clean7, giving PC labels and a PC start. All seven arms of a session then started from that PC start. The PC wrote these runs
to folders named h48m_<arm>_r<s> (dcsrl.history_start LOCAL_PREFIX). The frozen analysis scripts look for h48_<arm>_r<s> and
compute every start from the Mac's labels, so they cannot read these 21 searches unchanged.

Ibrahim's approval (24 Dec, 20:25:36 EET; transcript stamp 18:25:36Z): "Proceed with B1, including the analysis adapter, reading the PC's Attacker s9-s11
results and the sensitivity analysis excluding those sessions." Also: keep the original analysis scripts unchanged; test the
adapter on synthetic data and show it reproduces the original analysis exactly for unaffected sessions; use the PC's own history
labels for s9-s11 and check identical starting information across all arms within each session; freeze and hash before Real-A and
Wide stage-2 outcomes exist; the complete 15-session analysis stays primary; report the 12-session sensitivity analysis
whatever it shows; do not attribute differences only to hardware; describe the start-up check within its tested scope; keep
all predefined statistical procedures and disclose the departures.

## 2. What the adapter changes, and what it does not

Files: runs/v3/b1_adapter/stage2_pc_adapter.py (adapter), test_stage2_pc_adapter.py (tests), pc_mirror_copy.py (copies), this file.
None of them is tracked; nothing in scripts/, dcsrl/, configs/ or tests/ is changed.

The frozen scripts (scripts/stage2_analysis.py, stage2_complete.py, stage2_turbo_t.py; dcsrl/stage2_stats.py) are loaded
unchanged. stage2_turbo_t.py loads stage2_complete.py, which loads its own copy of stage2_analysis.py. In that one loaded copy, and
only while the adapter runs, four names are replaced:

| Name | Attacker s9, s10, s11 | Every other session |
|---|---|---|
| S2.run_dir, SC.run_dir | pc_mirror/search/attacker_v3/ac_sf70h_v3/clean7-v1/h48m_<run>_r<s> | exactly the path the original functions return (computed by them before anything is replaced) |
| S2.session_start | the frozen rule (fastest valid label among the session's 48 history setups, ties by key) on the PC's labels | the original function |
| S2.RUNS | only where the frozen main() functions write their reports: runs/v3/b1_adapter/out/full15/v3/ | (reads never use it) |

All checks, the gains, the cluster sign-flip tests, Holm, the intersection-union tests, the bootstrap intervals, the secondaries,
the TuRBO-T secondary and the report formats are the frozen code's own. The adapter never writes runs/v3/stage2_analysis.* or
runs/v3/stage2_turbo_t_secondary.*.

## 3. Inputs

- pc_mirror: for each finished PC search, state.json and (where it exists) meta.json; the three PC start-lap files
  attacker_v3_s<s>_clean7.json. Copied by pc_mirror_copy.py only after the PC's done marker exists. sha256 measured on the PC
  before and after each copy and on the Mac must agree; all recorded in pc_mirror/MANIFEST.json, with the PC's folder listing.
- Real-A and Wide (70 PC searches, read by the frozen code under their own names): before the analysis they are copied to the
  Mac with the same sha256 record (PC before and after, Mac), because the frozen checks cannot see a damaged file that still
  parses. That copy step changes no analysis rule.
- The PC machine name is DSP000107017L (the start-lap files' "machine" field; the PC's hostname).
- The PC start of each session (from the PC labels; the arms' own records must agree): s9 a2950a12 at 87.8746 s,
  s10 f88f46a0 at 87.8076 s, s11 74681c7a at 87.9072 s. With the Mac's labels s9 and s11 would start from other setups
  (d09b82ab, 80dbeba4) and s10 from the same setup with a label 2.3 ms different.

## 4. Pre-checks (any failure: nothing is computed, the reasons are printed)

1. FREEZE_B1.json: the adapter, its tests, this file and the six frozen files (scripts/stage2_analysis.py, stage2_complete.py,
   stage2_turbo_t.py, dcsrl/stage2_stats.py, dcsrl/history_start.py, dcsrl/relabel.py) have the recorded sha256.
2. DCSRL_LABEL_RULE=clean7.
3. MANIFEST.json: every mirror file is listed and has the recorded sha256, equal to the PC original's before and after the copy.
4. No Attacker s9-s11 search exists on the Mac under h48_ (a search must not exist under both names).
5. Each PC start-lap file: rule clean7, machine DSP000107017L, driver attacker_v3, its own session, a finite positive default, and
   labels for exactly the session's 48 setup keys (dcsrl.history_start.session_keys on the Mac), each None or finite positive.
6. Arm identity of every PC folder: meta.json "variant" = the run name for V0, V4, E, R and CMA-ES; state "arm" = TuRBO-T for
   TuRBO-T. TuRBO writes no meta.json and no arm field: it is identified by its path, its sha256 in the manifest and its
   structure (no meta.json, no arm field, a restart field, new proposals tagged turbo or design). Added after the critic session
   exchanged the V4 and E folders of s9 and the first version did not notice.
7. Identical starting information, for all seven arms of each session:
   - the start (key and label, 1e-9 s) is the PC session start;
   - V0, V4, E and R record the PC history in meta.json: runs ['local_relabel'], the session, local true, the PC default, 48 setups
     and the drivable count of the start-lap file; and one critic data hash, the same in state.json and meta.json;
   - CMA-ES: crash fitness = the PC default + 5 s, and the per-knob spread = what the dcsrl.history_start.cma_stds rule gives on the
     PC labels (the rule's re-implementation reproduces the Mac's s7 CMA-ES run exactly; real-data test 2);
   - TuRBO-T's source data hash = the critic arms' data hash.
   Not checked by the adapter: TuRBO's history inside its search.pkl. Its start label is checked, and that label exists only in
   the PC file. The critic session reported reading search.pkl on the PC for s9 (24 Dec 20:49: all 41 drivable history setups in
   TuRBO's model with the PC lap, none with the Mac lap) and repeats it for s10, s11 and the three TuRBO-T runs.

Then the frozen scripts' own checks run unchanged (rows, starts, completeness, pairing, session start, KL cap and finite actor
outputs, TuRBO-T source hash against V4's meta.json, finite GP fits).

## 5. Analyses

PRIMARY: the complete 15-session analysis. The frozen main() of stage2_analysis.py and of stage2_turbo_t.py, confirmatory mode,
unchanged. They refuse unless all 90 six-arm searches are complete and paired, and all 105 pass the blind check. Output:
out/full15/v3/stage2_analysis.{json,md} and out/full15/v3/stage2_turbo_t_secondary.{json,md}.

SENSITIVITY: the same 15-session table with Attacker s9, s10 and s11 left out. That leaves 12 sessions in 8 clusters (Attacker r1
{s7} and r2 {s8}; Real A and Wide 3 clusters each). Same statistics: dcsrl.stage2_stats.claims (C1-C6, Holm over the six at 0.025,
C4 and C5 intersection-union), the same secondaries (g16, E in place of V4, V4 - R) and the TuRBO-T secondary
(stage2_turbo_t.secondary, valid_shares, xfer_details). The smallest possible p is 1/256 = 0.0039, below the first Holm threshold
0.025/6 = 0.0042. Output: out/sens12/stage2_analysis_sens12.{json,md}, stage2_turbo_t_sens12.{json,md}.

Self-check on every run: the blocks the adapter rebuilds for the sensitivity analysis are first rebuilt for all 15 sessions and
must equal, exactly, what the frozen main() wrote; otherwise no sensitivity analysis is written.

The reports' git field reads dirty_code true because untracked files sit in scripts/ (for example scripts/stage2_monitor.py and
the R6b scripts); the code that ran is identified by the sha256 values in FREEZE_B1.json and out/PROVENANCE.json instead.

Reporting: both analyses are reported, whatever they show. The 15-session analysis is primary and is never replaced by the
12-session one. Agreement or disagreement between them is described, not tested. out/PROVENANCE.json records the hashes of the
inputs, the code and every output.

If a check refuses: nothing is analysed; the reasons go to Ibrahim and the critic. A rerun, a repair or an exclusion is Ibrahim's
decision and is documented as a further departure. The 12-session analysis is never promoted to primary.

## 6. Paper wording rules from this approval

- Differences between the 15- and 12-session results are not attributed to hardware alone. Attacker s9-s11 differ from s7-s8 in
  the session, in the machine (processor, operating system, library versions: torch 2.11 on the PC, 2.14 on the Mac) and in the
  labels. The 144 history setups of s9-s11 were driven on both machines: no drivable/undrivable disagreement; the 135 drivable ones
  differ by a median of 18.5 ms (90th percentile 46.6 ms, largest 151.1 ms) and the default by 24.5 ms (PC 89.0039 s, Mac
  89.0284 s); recomputed from the three start-lap files, 24 Dec 20:50, matching the critic's count. Within a session every arm ran
  on the same machine from the same start, so the paired differences compare arms on one machine.
- The start-up check (PC, 24 Dec 19:50-19:52) is described only within its scope: on the PC, two saved drive jobs (Real-A j102
  and Wide j09) were rebuilt up to the first action and one environment step, no lap, in 6 fresh processes each, alternating no
  OMP/MKL/OPENBLAS thread variables with all three set to 4. All 1,654 environment values after the build and all 2,552 after the
  reset, the first observation, the first action and the state after one step were equal, and nothing varied between processes.
  It did not test Mac against PC, whole laps, whole searches, the Attacker on the PC, or AC.
- Departures (manuscript table): c (Attacker s9-s11 on the PC with PC start laps), g (V0's spread on torch 2.11 for those sessions),
  the adapter (same statistics, reads the PC's runs under their PC names and starts), and the 12-session sensitivity analysis.

## 7. Evidence before the freeze

- Synthetic tests (test_stage2_pc_adapter.py, 27 tests): with the same data, the adapter's reports equal the frozen scripts' own
  reports on the original layout (claims, Holm, secondaries, TuRBO-T blocks, all 90 rows; only the 21 PC folder paths differ);
  rows of unaffected sessions do not depend on the PC data; the sensitivity block equals stage2_stats.claims on the 12 sessions
  (12 sessions, 8 clusters, 256 patterns); outputs stay in out/; the patches are undone. Refused: one arm with another start
  label; Mac labels for a PC session (refused by the adapter and, separately, by the frozen session-start check); a start-lap file
  of another machine, rule, session or default; start laps of other setups; a missing, short, NaN or repeated-key PC run; a search
  under both names; two arms' folders exchanged (V4/E, V0/R, TuRBO/CMA-ES, TuRBO/TuRBO-T); other history records; another data
  hash; another CMA-ES spread or crash fitness; a changed or unlisted mirror file; no freeze.
- Real-data tests (B1_REAL=1, read only, logged in VIEW_LOG.md): the Mac's Attacker s7 is read identically with and without the
  adapter (six arms, the start, the blind check); the CMA-ES spread rule reproduces the Mac's s7 run; the PC s9 runs start from
  a2950a12 at 87.8746 s with matching history records.
- Independent check (critic session, 24 Dec about 20:55, on the version before the identity check, adapter sha256 e1f97f75...):
  its own implementation of the statistics, written from the protocol text without project imports, agreed with the adapter on
  40 synthetic data sets, for 15 and for 12 sessions (480 claim decisions, 640 secondary results, 240 TuRBO-T comparisons at 48,
  4,200 single gains); 17 of 18 bad inputs were refused; the 18th, exchanged V4 and E folders, led to pre-check 6. It reruns its
  comparison on the frozen files.
