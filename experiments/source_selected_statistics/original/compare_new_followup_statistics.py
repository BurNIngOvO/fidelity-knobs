"""Compare independent declared-family statistics to actual NEW runner tables.

Only runs/<same new run>/followups paths, or their hash-bound immutable
snapshots, can be runner evidence. Historical CSVs are never a fallback.
"""
from __future__ import annotations
import argparse,csv,hashlib,io,json,math
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
from live_io import read_bytes,read_text

BASE=Path(__file__).resolve().parents[1]
STAGES={'duration':'02_duration','interaction':'03_interaction','precision':'02_duration/precision_sensitivity','omission':'05_omission'}
NUMERIC=['n_seeds','mean_delta','sd_delta','median_delta','equiv_delta','t_stat','p_t','w_stat','p_w','ci95_lo','ci95_hi','ci90_lo','ci90_hi','cohens_dz','tost_p','p_t_bh','tost_p_holm']
COMPLETE='COMPLETE_DECLARED_FAMILY_INDEPENDENT_NUMERIC_RECOMPUTATION'

def digest(b):return hashlib.sha256(b).hexdigest()
def writej(p,d):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def csvrows(raw):return list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))))
def outcsv(p,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r)) if rows else ['run_id','campaign','dataset','status']
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def number(v):
    if v is None or str(v).strip().lower() in {'','none','null','nan'}:return None
    x=float(v)
    if not math.isfinite(x):raise ValueError('Nonfinite runner statistic')
    return x
def key(row,stage):
    knob=row.get('knob_or_pair') if 'knob_or_pair' in row else row.get('knob') if stage in ['duration','precision'] else row.get('pair','')
    if stage=='omission':knob=''
    return (row['probe'],str(knob),float(row['level']),row['contrast'],row.get('unit',row.get('attack','macro')) or 'macro')

def compare(base=BASE,out=None,independent=None):
    base=Path(base).resolve();out=Path(out or base/'audit');out.mkdir(parents=True,exist_ok=True)
    metadata=out/'followup_independent_recomputation.json';contrast=out/'followup_independent_contrasts.csv'
    if independent is None:independent=json.loads(read_text(metadata))
    exported=base/'rerun_summaries/followup_per_attack_auc.csv';raw_export=read_bytes(exported)
    if independent.get('input_sha256')!=digest(raw_export):raise RuntimeError('Independent follow-up statistics do not match current export; recompute first')
    exported_rows=csvrows(raw_export);cells=csvrows(read_bytes(contrast));catalog_path=out/'new_followup_statistics_sources.json'
    prior=json.loads(read_text(catalog_path)).get('sources',[]) if catalog_path.exists() else []
    catalog={s['origin_path']:s for s in prior};numeric=[];families=[]
    def snapshot(origin):
        relative=origin.relative_to(base).as_posix()
        # Explicitly reject search backups and every historical source root.
        parts=origin.relative_to(base).parts
        if len(parts)<4 or parts[0]!='runs' or parts[2]!='followups':raise ValueError('Not an actual new-run source: '+relative)
        if origin.exists():
            raw=read_bytes(origin);h=digest(raw);dest=out/'new_followup_statistics_snapshots'/parts[1]/Path(*parts[3:-1])/(origin.stem+'.'+h[:16]+origin.suffix)
            dest.parent.mkdir(parents=True,exist_ok=True)
            if not dest.exists():dest.write_bytes(raw)
            entry={'origin_path':relative,'snapshot_path':dest.relative_to(base).as_posix(),'sha256':h,'bytes':len(raw),'provenance':'ACTUAL_NEW_RUNNER_OUTPUT','captured_utc':datetime.now(timezone.utc).isoformat()};catalog[relative]=entry
            return raw,entry
        entry=catalog.get(relative)
        if entry and entry.get('provenance')=='ACTUAL_NEW_RUNNER_OUTPUT':
            raw=read_bytes(base/entry['snapshot_path'])
            if digest(raw)!=entry['sha256']:raise RuntimeError('New runner statistics snapshot hash mismatch')
            return raw,entry
        return None,None
    for family in independent.get('families',[]):
        run=family.get('run_id');stage=family.get('campaign');ds=family.get('dataset');unit=family.get('unit_family','macro')
        result={'run_id':run,'campaign':stage,'dataset':ds,'unit_family':unit,'independent_family_status':family.get('status'),
            'status':'INCOMPLETE_NO_COMPLETE_NEW_INDEPENDENT_FAMILY','planned_cells':family.get('planned_cells'),
            'numeric_comparisons':0,'historical_csv_used_as_new_runner':False}
        if family.get('status')!=COMPLETE:families.append(result);continue
        folder=base/'runs'/run/'followups'/STAGES[stage]/ds
        table=folder/('per_attack_contrasts.csv' if unit=='per_attack' else 'contrasts.csv')
        table_raw,table_source=snapshot(table);summary_raw,summary_source=snapshot(folder/'results.json')
        if table_raw is None or summary_raw is None:
            result.update(status='INCOMPLETE_NEW_RUNNER_TABLE_OR_COMPLETED_RESULT_MISSING',expected_new_runner_path=table.relative_to(base).as_posix());families.append(result);continue
        summary=json.loads(summary_raw)
        if summary.get('dataset')!=ds or not (summary.get('completed') is True or summary.get('complete') is True):
            result.update(status='INCOMPLETE_NEW_RUNNER_SUMMARY_NOT_COMPLETE');families.append(result);continue
        # Bind completed summary to the SAME fresh checkpoint freeze signature.
        selected=[r for r in exported_rows if r['run_id']==run and r['campaign']==stage and r['dataset']==ds]
        snapshot_files={r['source_file']:r['source_sha256'] for r in selected};freezes=set()
        for filename,expected in snapshot_files.items():
            checkpoint=read_bytes(base/filename)
            if digest(checkpoint)!=expected:raise RuntimeError('Fresh checkpoint snapshot identity drift')
            for line in checkpoint.decode('utf-8-sig').splitlines():
                if line.strip():freezes.add(json.loads(line)['freeze'])
        frozen_raw,frozen_source=snapshot(folder/'FREEZE.json')
        frozen=json.loads(frozen_raw) if frozen_raw is not None else {}
        signature=summary.get('freeze') or frozen.get('signature')
        if not signature or freezes!={signature} or (frozen and frozen.get('signature')!=signature):
            result.update(status='MISMATCH_NEW_RESULT_CHECKPOINT_FREEZE_IDENTITY',checkpoint_freezes=sorted(freezes),summary_freeze=signature);families.append(result);continue
        actual=csvrows(table_raw);expected=[r for r in cells if r['run_id']==run and r['campaign']==stage and r['dataset']==ds and (r['unit']=='macro')==(unit=='macro')]
        actual_index={key(r,stage):(i,r) for i,r in enumerate(actual,2)};ind_index={key(r,stage):r for r in expected}
        json_rows=summary['per_attack_cells' if unit=='per_attack' else 'cells'];json_index={key(r,stage):r for r in json_rows}
        result.update(runner_table_source=table_source,runner_summary_source=summary_source,runner_freeze_source=frozen_source,
            checkpoint_freeze_signature=signature,actual_runner_cells=len(actual),independent_cells=len(expected),
            producer_contrast_policy_metadata=sorted({r.get('contrast_policy','') for r in actual}),
            independent_contrast_policy='range_1e-12; production common.paired_summary applies this precheck before paired_tests sd_zero label')
        if len(actual_index)!=len(actual) or len(ind_index)!=len(expected) or len(json_index)!=len(json_rows) or set(actual_index)!=set(ind_index) or set(json_index)!=set(ind_index) or len(expected)!=family['planned_cells']:
            result.update(status='MISMATCH_NEW_RUNNER_DECLARED_CELL_MEMBERSHIP');families.append(result);continue
        fields=NUMERIC+(['p_w_bh'] if stage=='omission' else []);start=len(numeric)
        for cellkey,ref in ind_index.items():
            lineno,row=actual_index[cellkey];jr=json_index[cellkey]
            for field in fields+['test_status']:
                iv=ref.get(field);rv=row.get(field);jv=jr.get(field)
                if field=='test_status':same=iv==rv==jv;delta=None;status='PASS' if same else 'MISMATCH_TEST_STATUS'
                else:
                    iv,rv,jv=number(iv),number(rv),number(jv)
                    same=iv==rv==jv if None in (iv,rv,jv) else math.isclose(iv,rv,rel_tol=1e-10,abs_tol=1e-10) and math.isclose(rv,jv,rel_tol=1e-10,abs_tol=1e-10)
                    delta=abs(iv-rv) if iv is not None and rv is not None else None
                    status='PASS' if same else 'MISMATCH_NUMERIC_OR_DEFINEDNESS'
                numeric.append({'run_id':run,'campaign':stage,'dataset':ds,'unit_family':unit,'probe':cellkey[0],
                    'knob_or_pair':cellkey[1],'level':cellkey[2],'contrast':cellkey[3],'unit':cellkey[4],
                    'field':field,'independent_value':iv,'new_runner_value':rv,'new_runner_result_json_value':jv,
                    'absolute_difference':delta,'status':status,'new_runner_csv_line':lineno,
                    'new_runner_csv_snapshot':table_source['snapshot_path'],'new_runner_csv_sha256':table_source['sha256']})
        observed=numeric[start:];counts=dict(Counter(r['status'] for r in observed))
        result.update(status='PASS_INDEPENDENT_VS_ACTUAL_NEW_RUNNER_STATISTICS' if all(r['status']=='PASS' for r in observed) else 'MISMATCH_NEW_RUNNER_STATISTICS',
            numeric_comparisons=len(observed),comparison_status_counts=counts,max_absolute_difference=max((r['absolute_difference'] or 0. for r in observed),default=None))
        families.append(result)
    failures=[f for f in families if f['status'].startswith('MISMATCH')]
    passed=[f for f in families if f['status']=='PASS_INDEPENDENT_VS_ACTUAL_NEW_RUNNER_STATISTICS']
    allcomplete=bool(families) and len(passed)==len(families)
    changed=digest(read_bytes(exported))!=digest(raw_export)
    status='INPUT_CHANGED_RERUN_REQUIRED' if changed else 'MISMATCH_NEW_RUNNER_STATISTICS' if failures else 'PASS_ALL_DECLARED_NEW_FOLLOWUP_FAMILIES' if allcomplete else 'PASS_AVAILABLE_COMPLETE_NEW_FAMILIES_OVERALL_INCOMPLETE' if passed else 'INCOMPLETE_NO_NEW_RUNNER_STATISTICS_VERIFIED'
    result={'created_utc':datetime.now(timezone.utc).isoformat(),'status':status,'input_sha256':digest(raw_export),
        'independent_contrast_csv_sha256':digest(read_bytes(contrast)),'input_changed_during_comparison':changed,'numeric_comparisons':len(numeric),'comparison_status_counts':dict(Counter(r['status'] for r in numeric)),
        'families':families,'complete_new_families_verified':len(passed),'declared_families_complete_and_compared':allcomplete,
        'runner_statistical_output_compared':bool(numeric),'historical_csv_used_as_new_runner':False,
        'historical_regression_role':'Separate tests/followup_independent_statistical_regression.json; no historical statistic table is substituted here.',
        'absolute_and_relative_numeric_tolerance':1e-10,'new_fits_or_scores':0,
        'scope':'Original declared family cells only; compare independent checkpoint-derived t/W/CI/BH/TOST/Holm against the actual same-run complete production CSV and result JSON. Missing families cannot pass.'}
    writej(catalog_path,{'created_utc':result['created_utc'],'sources':list(catalog.values()),'source_policy':'Only actual same-new-run output snapshots; no archived source substitution'})
    outcsv(out/'new_followup_statistics_comparison.csv',numeric);writej(out/'new_followup_statistics_comparison.json',result)
    report=['# 本轮 follow-up 生产统计表独立比对','',f'状态：`{status}`。已验收 {len(passed)} 个完整新 family；全部原 family 是否验收：{allcomplete}。',
        f'共 {len(numeric)} 个统计值/状态逐项比对，容差 abs=rel=1e-10。来源仅为 runs/<对应新run>/followups 中真实新 contrasts.csv / results.json，或其身份绑定快照；不用历史 CSV 代替新输出。',
        '', '| campaign | dataset | unit | comparisons | status |','|---|---|---|---:|---|']
    report += [f"| {f['campaign']} | {f['dataset']} | {f['unit_family']} | {f['numeric_comparisons']} | {f['status']} |" for f in families]
    report += ['', '证据：audit/new_followup_statistics_comparison.csv（原表行号/字段/值/哈希）、同名 JSON 和 audit/new_followup_statistics_sources.json。历史算术回归另列；本项通过不代表未完成的新全矩阵通过。']
    report_path=base/'reports/new_followup_statistics_comparison.md';report_path.parent.mkdir(parents=True,exist_ok=True);report_path.write_text('\n'.join(report)+'\n',encoding='utf-8')
    return result

def apply_comparison(independent,comparison):
    independent.update(runner_statistical_output_compared=comparison['runner_statistical_output_compared'],
        runner_statistics_comparison_status=comparison['status'],
        runner_statistics_all_declared_families_compared=comparison['declared_families_complete_and_compared'],
        runner_statistics_complete_new_families_verified=comparison['complete_new_families_verified'],
        runner_statistics_comparison_evidence='audit/new_followup_statistics_comparison.json')
    if comparison['status'].startswith('MISMATCH') or comparison['status']=='INPUT_CHANGED_RERUN_REQUIRED':
        independent['status']='MISMATCH';independent['runner_statistics_failure_reason']=comparison['status']
    return independent

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--base',type=Path,default=BASE);ap.add_argument('--out-dir',type=Path);a=ap.parse_args();base=a.base.resolve();out=a.out_dir or base/'audit';out.mkdir(parents=True,exist_ok=True)
    from recompute_followups import recompute
    independent=recompute(base,out,compare_runner_statistics=False);result=compare(base,out,independent)
    writej(out/'followup_independent_recomputation.json',apply_comparison(independent,result))
    print(json.dumps({k:result[k] for k in ['status','numeric_comparisons','complete_new_families_verified','declared_families_complete_and_compared','comparison_status_counts']},indent=2))
    return 1 if result['status'].startswith('MISMATCH') or result['status']=='INPUT_CHANGED_RERUN_REQUIRED' else 0
if __name__=='__main__':raise SystemExit(main())
