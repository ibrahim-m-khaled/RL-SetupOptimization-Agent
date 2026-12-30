"""Score game laps exactly like the OCD labels: Jad's style report (style_rl.drive.evaluate.zone_report) of each clean lap 2, then the
jad-v2-accept rule of dcsrl.jobs.label on the same record layout as a label job (standard lap + alternate starts)."""
from .. import jobs


def zone_of(bundle, ctrl):
    from style_rl.drive.evaluate import zone_report
    if not ctrl.result or not ctrl.result['clean']:
        return None
    return zone_report(ctrl.report(), bundle.zone_env())


def label(bundle, standard, alternates):
    """standard: LapController of the standard start; alternates: [(index, station_m, LapController or None, error text)]."""
    contract = bundle.info.get('style_contract')
    if contract is None:
        raise ValueError('bundle has no style_contract (re-export it with scripts/ac_bundle.py)')
    sr = standard.result
    starts = []
    for i, station, ctrl, err in alternates:
        row = {'index': i, 'station_m': station}
        if ctrl is None or ctrl.result is None:
            row.update(clean=False, end='runtime_error', error=err)
        else:
            r = ctrl.result
            row.update(clean=r['clean'], end=r['termination'] or r['truncation'], lap2_s=r['lap2_s'])
            if r['clean']:
                row['zone'] = zone_of(bundle, ctrl)
        starts.append(row)
    res = {'evaluated': True, 'det_clean': sr['clean'], 'det_end': sr['termination'] or sr['truncation'], 'det_lap2_s': sr['lap2_s'],
           'zone': zone_of(bundle, standard), 'starts': starts, 'n_starts': len(alternates), 'style_contract': contract}
    res['label_s'], res['reason'] = jobs.label(res)
    return res
