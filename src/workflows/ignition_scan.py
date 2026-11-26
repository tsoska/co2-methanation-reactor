"""Adaptive coolant continuation; finite-step candidates, not certified folds."""
from pathlib import Path
import copy
import csv
import hashlib
import json
import numpy as np
from .pseudohomogeneous_1d import read_config, run


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def save_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(path)


def settling(data, spec):
    t = data['time_s']
    mask = t >= t[-1] - spec['window_s'] - 1e-9
    T, C = data['T_K'][mask], data['C_mol_m3'][mask]
    if len(T) < 3:
        raise ValueError('Need at least three samples in the settling window')
    # Every cell and species must settle; absolute tolerance handles trace species.
    scale = spec['C_atol_mol_m3'] + spec['C_rtol'] * np.max(abs(C), axis=0)
    dT = float(np.max(np.ptp(T, axis=0)))
    dC = float(np.max(np.ptp(C, axis=0) / scale))
    return dT <= spec['T_tolerance_K'] and dC <= 1, dT, dC


def sharp(a, b, spec):
    return (abs(a['Tmax_C']-b['Tmax_C']) >= spec['refine_delta_T_K'] or
            abs(a['conversion']-b['conversion']) >= spec['refine_delta_X'])


class Scan:
    def __init__(self, base, spec, root):
        self.base, self.spec, self.root = base, spec, Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.rows, self.candidates = [], []
        sources = [Path(__file__), Path(__file__).with_name('pseudohomogeneous_1d.py')]
        sources += list(Path(__file__).parents[1].rglob('*.py'))
        code_hash = hashlib.sha256(b''.join(p.read_bytes() for p in sorted(set(sources)))).hexdigest()
        self.signature = digest({'base': base, 'scan': spec, 'code': code_hash})
        manifest = self.root/'manifest.json'
        if manifest.exists() and json.loads(manifest.read_text())['signature'] != self.signature:
            raise ValueError('Configuration/code changed. Choose a new --output-dir; old results are preserved.')
        save_json(manifest, {'signature': self.signature, 'base': base, 'scan': spec})
        self.count = 0

    def case(self, temperature, source, direction):
        self.count += 1
        if self.count > self.spec['max_cases']:
            raise RuntimeError('Case limit reached. Partial report saved; widen budget in a new output directory.')
        source_id = source['case_id'] if source else 'uniform'
        key = digest([self.signature, temperature, source_id])[:20]
        folder = self.root/'cases'/key
        folder.mkdir(parents=True, exist_ok=True)
        record = folder/'case.json'
        if record.exists():
            row = json.loads(record.read_text())
            row['direction'] = direction
            if not Path(row['restart']).exists():
                raise FileNotFoundError('Cached restart missing: '+row['restart'])
            print(f'Reuse {direction}: Tc={temperature:g} K', flush=True)
            return row
        cfg = copy.deepcopy(self.base)
        cfg['cooling']['temperature_K'] = temperature
        cfg['time']['t_end_s'] = self.spec['chunk_s']
        cfg['time']['outputs'] = 21
        cfg['output']['basename'] = 'reactor_1d'
        restart = source['restart'] if source else None
        consecutive = 0
        elapsed = 0.
        for i in range(round(self.spec['max_time_s']/self.spec['chunk_s'])):
            chunk = folder/f'chunk_{i:03d}'
            marker = chunk/'complete.json'
            if marker.exists():
                with np.load(chunk/'reactor_1d.npz', allow_pickle=False) as saved:
                    data = {k: saved[k] for k in ('time_s','T_K','C_mol_m3','CO2_boundary_deficit')}
            else:
                data, _ = run(cfg, plots=False, restart=restart, output_dir=chunk)
                save_json(marker, {'complete': True})
            restart = str((chunk/'reactor_1d.npz').resolve())
            elapsed += self.spec['chunk_s']
            ok, drift_T, drift_C = settling(data, self.spec)
            consecutive = consecutive+1 if ok else 0
            stable = consecutive >= self.spec['consecutive_windows'] and elapsed >= self.spec['min_time_s']
            print(f'{direction} Tc={temperature:g} K, t={elapsed:g}s, '
                  f'Tmax={data["T_K"][-1].max()-273.15:.3f} C, '
                  f'dT={drift_T:.3g} K, normalized dC={drift_C:.3g}, settled={stable}', flush=True)
            if stable: break
        row = dict(case_id=key, direction=direction, coolant_K=temperature,
                   Tmax_C=float(data['T_K'][-1].max()-273.15),
                   Tout_C=float(data['T_K'][-1,-1]-273.15),
                   conversion=float(data['CO2_boundary_deficit'][-1]),
                   settled=stable, simulated_time_s=elapsed,
                   window_T_range_K=drift_T, window_C_normalized_range=drift_C,
                   restart=restart, source_case=source_id)
        save_json(record, row)
        return row

    def accept(self, row):
        self.rows.append(row)
        self.report()
        if not row['settled']:
            raise RuntimeError('Case did not settle. Scan stopped to avoid treating transient lag as hysteresis. See summary.json.')

    def advance(self, previous, target, direction):
        trial = self.case(float(target), previous, direction)
        if not trial['settled']:
            self.accept(trial)
        width = abs(target-previous['coolant_K'])
        if sharp(previous, trial, self.spec) and width > self.spec['min_step_K']*(1+1e-9):
            # Restart every subdivision from the latest accepted state on this branch.
            middle = (target+previous['coolant_K'])/2
            left = self.advance(previous, middle, direction)
            return self.advance(left, target, direction)
        if sharp(previous, trial, self.spec):
            self.candidates.append({'direction': direction,
                'interval_K': sorted([previous['coolant_K'], target]),
                'delta_Tmax_K': trial['Tmax_C']-previous['Tmax_C'],
                'delta_conversion': trial['conversion']-previous['conversion'],
                'interpretation': 'Finite-step change: candidate only; may be a steep continuous response.'})
        self.accept(trial)
        return trial

    def report(self):
        comparisons = []
        up = {r['coolant_K']: r for r in self.rows if r['direction']=='up' and r['settled']}
        for row in self.rows:
            if row['direction'] != 'down' or not row['settled'] or row['coolant_K'] not in up: continue
            other = up[row['coolant_K']]
            with np.load(row['restart']) as a, np.load(other['restart']) as b:
                dt = float(np.max(abs(a['T_K'][-1]-b['T_K'][-1])))
                ca, cb = a['C_mol_m3'][-1], b['C_mol_m3'][-1]
                dc = float(np.max(abs(ca-cb)/(self.spec['C_atol_mol_m3']+self.spec['C_rtol']*np.maximum(abs(ca),abs(cb)))))
            comparisons.append(dict(coolant_K=row['coolant_K'], profile_difference_K=dt,
                concentration_difference_normalized=dc,
                candidate_multiplicity=dt>self.spec['branch_difference_K'] or dc>10))
        save_json(self.root/'summary.json', {'cases': self.rows, 'transition_candidates': self.candidates,
            'branch_comparisons': comparisons,
            'note': 'Numerical screening, not certified ignition/extinction. Confirm candidates with longer runs and grid/tolerance refinement. No detected difference does not prove uniqueness.'})
        if not self.rows: return
        with (self.root/'summary.csv').open('w', newline='') as f:
            writer=csv.DictWriter(f, fieldnames=list(self.rows[0]));writer.writeheader();writer.writerows(self.rows)
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1,2,figsize=(10,4),layout='constrained')
        for direction in ('up','down'):
            rows=[r for r in self.rows if r['direction']==direction and r['settled']]
            for ax, field, label in zip(axes, ('Tmax_C','conversion'), ('Maximum temperature (°C)','CO2 conversion')):
                ax.plot([r['coolant_K'] for r in rows],[r[field] for r in rows], 'o-' if direction=='up' else 'x--',label=direction)
                ax.set(xlabel='Coolant temperature (K)',ylabel=label);ax.grid(alpha=.25)
        for ax in axes: ax.legend()
        fig.savefig(self.root/'scan.png',dpi=150);plt.close(fig)

    def execute(self):
        lo, hi = self.spec['coolant_min_K'], self.spec['coolant_max_K']
        current = self.case(lo, None, 'up');self.accept(current)
        targets = list(np.arange(lo+self.spec['initial_step_K'],hi,self.spec['initial_step_K']))+[hi]
        for target in targets: current=self.advance(current,float(target),'up')
        # Descend through all accepted ascending temperatures for direct comparisons.
        targets=sorted({r['coolant_K'] for r in self.rows},reverse=True)
        top=dict(current,direction='down');self.accept(top)
        for target in targets[1:]: current=self.advance(current,target,'down')
        self.report()
        print(f'Completed. See {self.root / "scan.png"} and summary.json',flush=True)


def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='configs/koschany_1d.json')
    parser.add_argument('--scan',default='configs/ignition_scan.json')
    parser.add_argument('--output-dir',default='results/ignition_scan')
    args=parser.parse_args()
    spec=json.loads(Path(args.scan).read_text())
    validate(spec)
    base=read_config(args.config)
    Scan(base,spec,args.output_dir).execute()


def validate(s):
    required={'coolant_min_K','coolant_max_K','initial_step_K','min_step_K','chunk_s','window_s',
        'min_time_s','max_time_s','T_tolerance_K','C_atol_mol_m3','C_rtol','consecutive_windows',
        'refine_delta_T_K','refine_delta_X','branch_difference_K','max_cases'}
    if set(s)!=required or any(not isinstance(v,(int,float)) or isinstance(v,bool) or not np.isfinite(v) or v<=0 for v in s.values()):
        raise ValueError('Scan settings must contain exactly the documented positive numeric keys')
    if not (s['coolant_min_K']<s['coolant_max_K'] and s['min_step_K']<=s['initial_step_K'] and
            0.1*s['chunk_s']<=s['window_s']<=s['chunk_s'] and s['min_time_s']<=s['max_time_s'] and
            s['max_time_s']>=s['chunk_s']*s['consecutive_windows']):
        raise ValueError('Inconsistent scan range, time windows or step bounds')
    if any(type(s[k]) is not int for k in ('max_cases','consecutive_windows')) or s['consecutive_windows']<2:
        raise ValueError('Use integer budgets and at least two consecutive settling windows')
    if not np.isclose(s['max_time_s']/s['chunk_s'],round(s['max_time_s']/s['chunk_s'])):
        raise ValueError('max_time_s must be an integer multiple of chunk_s')


if __name__=='__main__': main()
