"""AC setup files of the OCD setups to validate in the game.

    python -m dcsrl.ac.setups list                                   # the setups (default + best setup of each policy_reg run per driver)
    python -m dcsrl.ac.setups write --template T.ini --out DIR       # render + check every file; DIR/<name>.ini and DIR/manifest.json
    python -m dcsrl.ac.setups write --template T.ini --out DIR --manifest runs/ac/setups/manifest.json   # on the PC: the setups from the Mac's manifest
    python -m dcsrl.ac.setups write --template T.ini --out DIR --manifest M --cold-pressure 11   # same setups, cold tyre pressure 11 psi
    python -m dcsrl.ac.setups install --from DIR --track TRACK [--layout L]   # copy into Documents/Assetto Corsa/setups/ks_ferrari_sf70h/<track>

Template: the AC default setup of the SF70H, saved once by the game at Monza (Garage > Setup > Save, e.g. as dcsrl_template). Each file is
that text with only the sections of the 15 knobs replaced (rlsetup.assetto.car_probe.setups.render does the same for the probe items), so
everything else the game writes (tyres, fuel, ...) stays the game's own. Hard rule (Ibrahim): every section of every file is checked
against F1MODELL's setup.ini MIN..MAX and click grid before anything is written; one violation writes nothing. The template's knob
values must equal the AC default (ACSetup()): otherwise it is not the default setup and the run stops.

Names: dcsrl_<nn>_<found by>_<run>_<digest8>.ini, e.g. dcsrl_01_attacker_v2_policy_reg_r0_f0e22396.ini; --setup-id of the runner = the stem.
"""
import argparse
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CAR = 'ks_ferrari_sf70h'
RUN_PREFIXES = ('policy_reg', 'critic_ppo')     # Ibrahim, 6 Dec: our setup agent's setups first (01-06); 8 Dec: + the critic + PPO actor (07-12)


def chosen(drivers=('attacker_v2', 'real_a_v2'), run_prefixes=RUN_PREFIXES):
    """[(stem, ACSetup, provenance)]: the default setup, then, per run prefix in order and per driver, the best setup of every
    <prefix>_r* run (so the numbers of earlier prefixes never move)."""
    from ..paths import configure
    configure()
    sys.path.insert(0, str(ROOT / 'scripts'))
    from cross_eval import best_setups
    from .. import problem
    out = [('dcsrl_00_default', problem.default_setup(), {'found_by': 'default', 'run': 'default', 'own_label_s': None})]
    for prefix in run_prefixes:
        for d in drivers:
            for s in best_setups(d):
                if not s['run'].startswith(prefix + '_r'):
                    continue
                stem = f"dcsrl_{len(out):02d}_{d}_{s['run']}_{s['setup'].digest()[:8]}"
                out.append((stem, s['setup'], {'found_by': d, 'run': s['run'], 'own_label_s': s['own_label_s'],
                                               'digest': s['setup'].digest()}))
    return out


def ocd_labels():
    """{digest: {driver: label}} from the held-out cross table and the paper's cross table, when present."""
    out = {}
    for path, key in ((ROOT / 'runs/search/cross_heldout_ac_sf70h_v2/jad-v2-accept/heldout.json', 'heldout_12_starts'),
                      (ROOT / 'runs/search/cross_ac_sf70h_v2/jad-v2-accept/cross.json', 'paper_cross_8_starts')):
        if not path.is_file():
            continue
        data = json.loads(path.read_text())
        rows = data['rows'] if isinstance(data, dict) else data
        for r in rows:
            labs = {d: v['label_s'] for d, v in r['heldout'].items()} if 'heldout' in r else r['laps']
            out.setdefault(r['key'], {})[key] = labs
    return out


def render(setup, template_text, bounds):
    """Template text with the 15 knobs' sections set to `setup` (strict: SetupBoundsError if a value is outside setup.ini or off its grid)."""
    from rlsetup.assetto.car_probe.setups import SetupBoundsError
    changes = {}
    for sec, saved in setup.saved_values().items():
        ib = bounds.item(sec)
        if ib is None:
            raise SetupBoundsError(f'[{sec}] is not an item of setup.ini')
        why = ib.problems(saved)
        if why:
            raise SetupBoundsError(f'[{sec}] VALUE={saved}: ' + '; '.join(why))
        changes[sec] = int(round(saved)) if abs(saved - round(saved)) < 1e-6 else saved
    nl = '\r\n' if '\r\n' in template_text else '\n'
    lines, cur, done = [], None, set()
    for line in template_text.splitlines():
        m = re.match(r'^\s*\[(.+)\]\s*$', line)
        if m:
            cur = m.group(1)
        elif cur in changes and re.match(r'^\s*VALUE\s*=', line):
            line = f'VALUE={changes[cur]}'
            done.add(cur)
        lines.append(line)
    missing = [s for s in changes if s not in done]
    if missing:
        raise ValueError(f'the template has no VALUE for {missing}: is it a setup file the game saved for the SF70H?')
    return nl.join(lines) + nl, changes


class _Saved:
    """A setup known only by its saved values (from a manifest)."""
    def __init__(self, f):
        self.f = f

    def saved_values(self):
        return {k: float(v) for k, v in self.f['saved_values'].items()}

    def digest(self):
        return self.f['digest']

    def to_dict(self):
        return self.f['setup']


def from_manifest(path):
    files = json.loads(Path(path).read_text())['files']
    keep = ('found_by', 'run', 'own_label_s')
    return [(f['setup_id'], _Saved(f), {k: f.get(k) for k in keep}) for f in files], {f['digest']: f.get('ocd_labels', {}) for f in files}


def write(template, out, manifest=None, cold_pressure=None, drivers=None, prefixes=None):
    from ..paths import configure
    configure()
    from rlsetup.assetto.car_probe.setups import SetupBounds, assert_inside_bounds, ini_dict, read_template
    bounds = SetupBounds.load()
    ttext = read_template(template)
    tvals = ini_dict(ttext)
    if manifest:
        setups, labels = from_manifest(manifest)
        if setups[0][0] != 'dcsrl_00_default':
            raise SystemExit('the manifest must start with dcsrl_00_default')
        default = setups[0][1].saved_values()
    else:
        from rlsetup.ac.knobs import ACSetup
        setups, labels = chosen(*_pick(drivers, prefixes)), ocd_labels()
        default = ACSetup().saved_values()
    tv = {s: tvals.get(s, {}).get('VALUE') for s in default}
    missing = [s for s, v in tv.items() if v is None]
    if missing:
        raise SystemExit(f'the template has no VALUE for {missing}: is it a setup file the game saved for the SF70H?')
    # The game's default camber is -2.9 / -1.9 deg (rlsetup.ac.knobs.CAMBER_LIKELY_AC_DEFAULT_U, confirmed in game 6 Dec 2026); the
    # setups keep the OCD replica's camber (default 0), as Ibrahim decided, so the template is checked against the game default there.
    from rlsetup.ac.knobs import CAMBER_LIKELY_AC_DEFAULT_U as CAM
    game_default = dict(default, CAMBER_LF=CAM[0], CAMBER_RF=CAM[0], CAMBER_LR=CAM[1], CAMBER_RR=CAM[1])
    off = {s: (tv[s], v) for s, v in game_default.items() if abs(float(tv[s]) - v) > 1e-6}
    if off:
        raise SystemExit(f'the template is not the AC default setup in these sections (template, default): {off}')
    if cold_pressure is not None:
        # Tyre-pressure test (Ibrahim's OK, 6 Dec 2026): the game's cold 17 psi runs about 25.6 psi hot against PRESSURE_IDEAL=20 of the SS
        # tyre; the same cold pressure on all four tyres of every file, checked against setup.ini like every other section. Names get _p<psi>.
        ttext, n_p = _set_pressure(ttext, cold_pressure)
        if n_p != 4:
            raise SystemExit(f'the template has {n_p} PRESSURE_* values, expected 4')
        setups = [(f'{stem}_p{cold_pressure:g}', s, dict(prov, cold_pressure_psi=cold_pressure)) for stem, s, prov in setups]
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f'{out} is not empty')
    source = manifest
    texts, manifest = {}, {'template': str(template), 'car': CAR, 'source_manifest': str(source) if source else None,
                           'cold_pressure_psi': cold_pressure, 'files': []}
    for stem, setup, prov in setups:
        text, changes = render(setup, ttext, bounds)
        texts[f'{stem}.ini'] = text
        manifest['files'].append({'file': f'{stem}.ini', 'setup_id': stem, **prov, 'digest': setup.digest(), 'setup': setup.to_dict(),
                                  'saved_values': changes, 'ocd_labels': labels.get(setup.digest(), {})})
    n = assert_inside_bounds(texts, bounds, ttext)
    out.mkdir(parents=True, exist_ok=True)
    for name, text in texts.items():
        (out / name).write_text(text, encoding='utf-8', newline='')
    manifest['sections_checked'] = n
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=1, default=float))
    for f in manifest['files']:
        print(f"{f['file']:58s} OCD own label {f['own_label_s']}")
    print(f'{len(texts)} files, {n} sections checked against setup.ini -> {out}')


def _set_pressure(text, psi):
    nl = '\r\n' if '\r\n' in text else '\n'
    lines, cur, n = [], None, 0
    for line in text.splitlines():
        m = re.match(r'^\s*\[(.+)\]\s*$', line)
        if m:
            cur = m.group(1)
        elif cur in ('PRESSURE_LF', 'PRESSURE_RF', 'PRESSURE_LR', 'PRESSURE_RR') and re.match(r'^\s*VALUE\s*=', line):
            line = f'VALUE={psi:g}'
            n += 1
        lines.append(line)
    return nl.join(lines) + nl, n


def install(src, track, layout=''):
    from ..paths import configure
    configure()
    from rlsetup.assetto.car_probe.setups import ac_docs_dir, setup_dirs
    dirs = setup_dirs(CAR, track, layout, ac_docs_dir(), generic=False)
    d = Path(dirs[0][0])
    d.mkdir(parents=True, exist_ok=True)
    for f in sorted(Path(src).glob('dcsrl_*.ini')):
        dst = d / f.name
        if dst.exists() and dst.read_bytes() != f.read_bytes():
            raise SystemExit(f'{dst} exists with other content')
        shutil.copyfile(f, dst)
        print(f'{f.name} -> {d}')


def _pick(drivers, prefixes):
    return (tuple(drivers) if drivers else ('attacker_v2', 'real_a_v2'), tuple(prefixes) if prefixes else RUN_PREFIXES)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    ls = sub.add_parser('list')
    w = sub.add_parser('write')
    for q in (ls, w):   # car v3 (Ibrahim, 13 Dec): e.g. --drivers attacker_v3 --prefixes policy_random
        q.add_argument('--drivers', nargs='+', default=None, help='drivers whose best setups to take (default: attacker_v2 real_a_v2)')
        q.add_argument('--prefixes', nargs='+', default=None, help=f'run prefixes, in order (default: {" ".join(RUN_PREFIXES)})')
    w.add_argument('--template', required=True)
    w.add_argument('--out', required=True)
    w.add_argument('--manifest', default=None, help="render the setups listed in this manifest (the Mac's runs/ac/setups/manifest.json)")
    w.add_argument('--cold-pressure', type=float, default=None, help='cold tyre pressure (psi) on all four tyres; file names get _p<psi>')
    i = sub.add_parser('install')
    i.add_argument('--from', dest='src', required=True)
    i.add_argument('--track', required=True, help="TrackName of the preflight (the game's folder name)")
    i.add_argument('--layout', default='', help='TrackConfiguration of the preflight')
    a = ap.parse_args(argv)
    if a.cmd == 'list':
        for stem, s, prov in chosen(*_pick(a.drivers, a.prefixes)):
            print(stem, prov.get('own_label_s'), json.dumps(s.to_dict(), sort_keys=True))
    elif a.cmd == 'write':
        write(a.template, a.out, a.manifest, a.cold_pressure, a.drivers, a.prefixes)
    else:
        install(a.src, a.track, a.layout)


if __name__ == '__main__':
    main()
