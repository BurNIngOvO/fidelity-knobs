"""Producer/RNG identities must prevent stale checkpoint reuse (C02)."""
import copy
import json
from pathlib import Path
import sys

import pytest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from step3 import manifest as mf
from step3 import main as runner
from step3.rng import load_profile
from synth_dataset import SynthConfig


def test_code_hash_change_is_incompatible_but_git_description_is_not():
    a={"code":{"git_revision":"old","files":{"knobs.py":"a"}}}
    b=copy.deepcopy(a)
    b['code']['files']['knobs.py']='b'
    assert mf.incompatible_fields(a,b)==['code']
    b=copy.deepcopy(a)
    b['code']['git_revision']='new-documentation-commit'
    assert mf.incompatible_fields(a,b)==[]


def test_same_named_profile_content_change_is_bound(tmp_path):
    p=tmp_path/'rng.json'
    spec={'name':'custom','cells':[{'dataset':'*','knobs':[1], 'seeds':[42],
                                  'rule':'current','evidence':'verified'}]}
    p.write_text(json.dumps(spec),encoding='utf-8')
    a=mf.rng_identity(load_profile(p))
    spec['cells'][0]['rule']='legacy'
    p.write_text(json.dumps(spec),encoding='utf-8')
    b=mf.rng_identity(load_profile(p))
    assert a['name']==b['name']
    assert mf.incompatible_fields({'rng_identity':a},{'rng_identity':b})==['rng_identity']


def test_schema_two_cannot_silently_resume(tmp_path):
    (tmp_path/'run_manifest.json').write_text('{"schema_version":2}',encoding='utf-8')
    assert mf.load_manifest(tmp_path) is None


@pytest.fixture(scope='module')
def completed(tmp_path_factory):
    folder=tmp_path_factory.mktemp('identity')
    cfg=SynthConfig(folder)
    source=folder/'original'
    runner.run_step3(cfg,knobs=[1],levels=[0.],seeds=[42],v4=False,
                     mode='fresh',run_dir=source)
    return folder,cfg,source


@pytest.mark.parametrize('field,value',[('code',{'files':{'changed.py':'bad'}}),
                                        ('environment',{'python':'different'}),
                                        ('rng_identity',{'name':'current','effective_sha256':'different'})])
def test_actual_resume_rejects_bad_identity_before_fits(completed,tmp_path,monkeypatch,field,value):
    folder,cfg,source=completed
    edited=tmp_path/'oldrun'
    edited.mkdir()
    manifest=json.loads((source/'run_manifest.json').read_text(encoding='utf-8'))
    manifest[field]=value
    (edited/'run_manifest.json').write_text(json.dumps(manifest),encoding='utf-8')
    (edited/'step3_checkpoint.jsonl').write_bytes((source/'step3_checkpoint.jsonl').read_bytes())
    def no_fit(*args,**kwargs):
        raise AssertionError('A mismatched producer must not fit anything')
    monkeypatch.setattr(runner,'train_all_baselines',no_fit)
    with pytest.raises(ValueError,match='differs on'):
        runner.run_step3(cfg,knobs=[1],levels=[0.],seeds=[42],v4=False,
                         mode='resume',resume_from=edited,run_dir=tmp_path/'newrun')


def test_destination_checkpoint_also_needs_compatible_identity(completed,tmp_path,monkeypatch):
    folder,cfg,source=completed
    dest=tmp_path/'existing_destination'
    dest.mkdir()
    manifest=json.loads((source/'run_manifest.json').read_text(encoding='utf-8'))
    manifest['code']['files']['src/step3/knobs.py']='another-producer'
    original_text=json.dumps(manifest)
    (dest/'run_manifest.json').write_text(original_text,encoding='utf-8')
    (dest/'step3_checkpoint.jsonl').write_bytes((source/'step3_checkpoint.jsonl').read_bytes())
    def no_fit(*args,**kwargs):
        raise AssertionError('A bad destination must not contribute rows or fit')
    monkeypatch.setattr(runner,'train_all_baselines',no_fit)
    with pytest.raises(ValueError,match='differs on'):
        runner.run_step3(cfg,knobs=[1],levels=[0.],seeds=[42],v4=False,
                         mode='resume',resume_from=source,run_dir=dest)
    assert (dest/'run_manifest.json').read_text(encoding='utf-8')==original_text


@pytest.mark.parametrize('checkpoint_name',['step3_checkpoint.jsonl','step3_checkpoint_seed123.jsonl'])
def test_failed_fresh_never_relabels_existing_checkpoint(completed,tmp_path,checkpoint_name):
    folder,cfg,source=completed
    dest=tmp_path/'oldrun'
    dest.mkdir()
    original_manifest='{"schema_version":2,"code":{"files":{"old":"producer"}}}'
    (dest/'run_manifest.json').write_text(original_manifest,encoding='utf-8')
    original_rows=(source/'step3_checkpoint.jsonl').read_bytes()
    (dest/checkpoint_name).write_bytes(original_rows)
    with pytest.raises(ValueError,match='checkpoint data'):
        runner.run_step3(cfg,knobs=[1],levels=[0.],seeds=[42],v4=False,
                         mode='fresh',run_dir=dest)
    assert (dest/'run_manifest.json').read_text(encoding='utf-8')==original_manifest
    assert (dest/checkpoint_name).read_bytes()==original_rows
    assert not (dest/'knob_definitions.json').exists()


def test_resume_rejects_nonexistent_source_before_data_loading(tmp_path,monkeypatch):
    cfg=SynthConfig(tmp_path)
    monkeypatch.setattr(runner,'load_benign_arrays',lambda *a,**k:pytest.fail('typo in resume path reached loading'))
    with pytest.raises(FileNotFoundError,match='does not exist'):
        runner.run_step3(cfg,knobs=[1],levels=[0.],seeds=[42],v4=False,
                         mode='resume',resume_from=tmp_path/'missing',run_dir=tmp_path/'new')


def test_parsed_values_are_part_of_input_identity():
    a=np.array([1.,2.])
    b=np.array([1.,3.])
    assert mf.parsed_array_identity((a,))!=mf.parsed_array_identity((b,))


def test_nonfinite_scores_cannot_be_checkpointed_as_completed(tmp_path,monkeypatch):
    cfg=SynthConfig(tmp_path)
    output=tmp_path/'failed_run'
    monkeypatch.setattr(runner,'train_all_baselines',lambda *a,**k:{'timing':object()})
    monkeypatch.setattr(runner,'score_model',lambda name,model,ts,*args:np.full(len(ts),np.nan))
    with pytest.raises(RuntimeError,match='not checkpointed'):
        runner.run_step3(cfg,knobs=[1],levels=[0.],seeds=[42],v4=False,
                         mode='fresh',run_dir=output)
    assert not (output/'step3_checkpoint.jsonl').exists()
    failure=json.loads((output/'scoring_failure.json').read_text(encoding='utf-8'))
    assert failure['probe']=='timing' and failure['seed']==42


def test_main_rejects_nonbenign_labels_even_if_loader_is_bypassed(tmp_path,monkeypatch):
    cfg=SynthConfig(tmp_path)
    arrays=list(runner.load_benign_arrays(cfg,max_frames=1_000_000))
    arrays[-1]=np.ones_like(arrays[-1])
    monkeypatch.setattr(runner,'load_benign_arrays',lambda *a,**k:tuple(arrays))
    monkeypatch.setattr(runner,'train_all_baselines',lambda *a,**k:pytest.fail('invalid training labels reached fitting'))
    with pytest.raises(ValueError,match='benign'):
        runner.run_step3(cfg,knobs=[1],levels=[0.],seeds=[42],v4=False,
                         mode='fresh',run_dir=tmp_path/'bad_labels')
