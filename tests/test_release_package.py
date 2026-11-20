"""Release layout/metadata paths; synthetic fixtures only."""
import importlib.util
import json
from pathlib import Path
import sys

import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from configs.mirgu import MirguConfig


def test_mirgu_plural_upstream_layout_has_same_interval_labels(tmp_path):
    attack=tmp_path/'Attacks'
    folder=attack/'Real_attacks';folder.mkdir(parents=True)
    (folder/'DoS_attack.log').write_text('(1.000000) can0 100#AA\n',encoding='ascii')
    (attack/'Attacks_metadata.json').write_text(json.dumps({'DoS_attack':{'injection_interval':[1,2]}}),encoding='utf-8')
    cfg=MirguConfig(data_root=tmp_path)
    files=cfg.get_attack_files()
    assert len(files)==1 and files[0].attack_intervals==[(1.,2.)]
    assert cfg.label_from_metadata(1.,files[0])=='T'
    assert cfg.label_from_metadata(2.,files[0])=='T'


def test_scalar_reference_manifest_preserves_bytes():
    import hashlib
    spec=json.loads((ROOT/'provenance/reference_results_manifest.json').read_text(encoding='utf-8'))
    assert spec['files']
    for row in spec['files']:
        assert hashlib.sha256((ROOT/row['path']).read_bytes()).hexdigest()==row['sha256']
        assert not row['path'].endswith(('.npz','.npy','.joblib','.pt'))


def test_reference_plan_has_no_fit_or_raw_data_stage(tmp_path):
    spec=importlib.util.spec_from_file_location('_release_reference',ROOT/'scripts/reproduce_reference.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    commands=module.plan(tmp_path/'out')
    assert len(commands)==7
    assert all('src/run.py' not in item['argv'][2].replace('\\','/') for item in commands)
    assert all('--out-dir' in item['argv'] for item in commands)
