"""Run a search script under the style-free label rule (23 Dec 2026):  python scripts/c7.py SCRIPT ARGS...
Sets DCSRL_LABEL_RULE=clean7 before anything imports dcsrl.jobs (which reads the rule once), then runs SCRIPT as __main__ with ARGS,
so a queue file can hold clean7 searches without changing the queue runner (scripts/v3_queue_file.sh runs `python SCRIPT ARGS`)."""
import os
import runpy
import sys

os.environ['DCSRL_LABEL_RULE'] = 'clean7'
if len(sys.argv) < 2:
    raise SystemExit(__doc__)
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name='__main__')
