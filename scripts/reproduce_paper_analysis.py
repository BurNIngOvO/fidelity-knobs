"""Plan or run paper arithmetic on explicit inputs; never trains an IDS.

Default is a plan. Supply --execute to run in a new output directory. Frozen
paper inputs and new experimental outputs are separate populations; the code
does not fill missing new results with archived values.
"""
from pathlib import Path
import argparse
import json
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('analysis', choices=['dr', 'eligibility', 'endpoint-groups'])
    p.add_argument('--results', action='append', metavar='DATASET=PATH')
    p.add_argument('--inputs', type=Path, help='explicit archived scalar-AUC CSV')
    p.add_argument('--expected', type=Path, help='optional endpoint summary CSV')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--execute', action='store_true')
    a = p.parse_args()
    bundled = a.inputs is None and a.analysis != 'dr'
    if a.analysis == 'eligibility' and a.inputs is None:
        a.inputs = ROOT/'reference_results/eligibility_sensitivity/auc_inputs.csv'
    if a.analysis == 'endpoint-groups' and a.inputs is None:
        a.inputs = ROOT/'reference_results/endpoint_group_comparison/endpoint_auc_inputs.csv'
        if a.expected is None:
            a.expected = ROOT/'reference_results/endpoint_group_comparison/endpoint_group_comparison.csv'
    output = a.output.resolve()
    if output.exists():
        p.error('Use a new output directory')
    if a.analysis == 'dr':
        if not a.results:
            p.error('DR analysis requires one or more explicit --results DATASET=PATH')
        cmd = [sys.executable, '-B', str(ROOT/'src/step3/compute_v4_dr.py'), '--out-dir', str(output)]
        for value in a.results:
            dataset, sep, filename = value.partition('=')
            if not sep or dataset not in ['car_hacking', 'mirgu', 'road']:
                p.error(f'Invalid result mapping: {value}')
            cmd += ['--results', dataset+'='+str(Path(filename).resolve())]
    elif a.analysis == 'eligibility':
        if a.inputs is None:
            p.error('Eligibility arithmetic requires --inputs per-attack AUC CSV')
        cmd = [sys.executable, '-B', str(ROOT/'experiments/eligibility/reproduce_thresholds.py'),
               '--inputs', str(a.inputs.resolve()), '--out', str(output/'gate_recomputed.json')]
    else:
        if a.inputs is None:
            p.error('Endpoint arithmetic requires --inputs macro-AUC CSV')
        cmd = [sys.executable, '-B', str(ROOT/'experiments/endpoint_groups/reproduce.py'),
               '--inputs', str(a.inputs.resolve()), '--output', str(output)]
        if a.expected:
            cmd += ['--expected', str(a.expected.resolve())]
    print(json.dumps({'analysis': a.analysis, 'command': cmd, 'execute': a.execute,
                      'source_population': ('bundled archived scalar references' if bundled else 'exactly supplied scalar files')
                      + '; no model or frame-score identity claim'}, indent=2))
    if not a.execute:
        return 0
    if a.analysis == 'eligibility':
        output.mkdir(parents=True)
    return subprocess.call(cmd, cwd=ROOT)


if __name__ == '__main__':
    raise SystemExit(main())
