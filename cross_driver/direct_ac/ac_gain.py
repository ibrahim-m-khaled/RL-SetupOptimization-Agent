"""Read only. Paired AC gain of every setup over the AC default, start by start: default lap on a start = mean over the driver's default drives
that are clean there; gain = mean over the starts clean in the setup's drive of (default lap - lap). Starts lost to telemetry are left out of
the clean share. Starts lost to the gearbox-in-neutral fault (drives 201, 50, 40; found 27 Dec, Addendum 4) are left out too."""
import json, sys
from pathlib import Path
import numpy as np
B = str(Path(__file__).resolve().parents[1] / 'runs/ac_finetune_27dec') + '/'
T = json.load(open(B + 'ac_table.json')); TAGS = ['standard'] + [f'alt{i}' for i in range(8)]
NEUTRAL = {'dcsrl_201_real_a_v3_s7_turbo_194c7d67_mapped': ('alt4', 'alt5', 'alt6', 'alt7'),
           'dcsrl_50_real_a_v3_critic_ppo_history_r0_6d91918f_mapped': ('alt4', 'alt5', 'alt6', 'alt7'),
           'dcsrl_40_km_rod_rear_u_m300': ('alt0', 'alt1', 'alt3', 'alt5')}


def table(driver):
    rs = [r for r in T['rows'] if r['driver'] == driver]
    defs = [r for r in rs if r['drive'].startswith('dcsrl_00_default')]
    D = {t: [r['starts'][t]['lap2'] for r in defs if t in r['starts'] and r['starts'][t]['clean']] for t in TAGS}
    dm = {t: float(np.mean(v)) for t, v in D.items() if v}
    out = {}
    for r in rs:
        o = out.setdefault(r['digest'], dict(drives=[], setup=r['setup'], x=r['x'], n=0, clean=0, fault=0, std=None, d=[], laps=[]))
        o['drives'].append(r['drive'])
        for t, q in r['starts'].items():
            if q['fault'] or t in NEUTRAL.get(r['drive'], ()):
                o['fault'] += 1; continue
            o['n'] += 1; o['clean'] += q['clean']
            if t == 'standard': o['std'] = (o['std'] or False) or q['clean']
            if q['clean'] and t in dm: o['d'].append((t, dm[t] - q['lap2'])); o['laps'].append(q['lap2'])
    for o in out.values():
        o['share'] = o['clean'] / o['n'] if o['n'] else None
        o['gain'] = float(np.mean([v for _, v in o['d']])) if o['d'] else None; o['sd'] = float(np.std([v for _, v in o['d']], ddof=1)) if len(o['d']) > 1 else None
    return out, D


if __name__ == '__main__':
    for drv in ('real_a_v3', 'attacker_v3', 'wide_v3'):
        o, D = table(drv)
        print(drv, 'default lap per start:', {t: [round(x, 3) for x in v] for t, v in D.items()})
        a = [np.ptp(v) for v in D.values() if len(v) > 1]
        print('  range between default drives on the same start: median', round(float(np.median(a)), 3), 'max', round(float(np.max(a)), 3)) if a else None
        for k, r in sorted(o.items(), key=lambda kv: -(kv[1]['gain'] if kv[1]['gain'] is not None else -9)):
            print(f"  {r['drives'][0][6:52]:46s} x{len(r['drives'])} clean {r['clean']}/{r['n']} (lost {r['fault']}) std {r['std']!s:5} gain {r['gain'] if r['gain'] is None else round(r['gain'], 3)!s:>7} sd {r['sd'] and round(r['sd'], 3)}")
