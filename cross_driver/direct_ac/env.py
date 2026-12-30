"""Environment of the clean-lap rule (as scripts/c7.py), set before anything imports dcsrl. Import first."""
import os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if os.environ.get('OCD_FIRST_LAP_DIR'):
    os.environ['OCD_FIRST_LAP_DIR'] = str(Path(os.environ['OCD_FIRST_LAP_DIR']).expanduser().resolve())
os.chdir(ROOT)
os.environ['DCSRL_LABEL_RULE'] = 'clean7'
os.environ['DCSRL_CAR'] = 'configs/car_v3.json'
os.environ.pop('DCSRL_HISTORY_LOCAL', None); os.environ.pop('DCSRL_HISTORY_SESSION', None)
for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(k, '2')
sys.path[:0] = [str(ROOT / 'direct_ac'), str(ROOT), str(ROOT / 'scripts')]
import torch
torch.set_num_threads(2)
from dcsrl.paths import configure
configure()
