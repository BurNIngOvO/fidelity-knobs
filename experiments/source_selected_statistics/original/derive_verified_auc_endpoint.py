"""Create a one-field derived input from one fully proved integer-U endpoint.

Never changes raw CSV/receipts/NPZ/models and never runs downstream checks.
"""
from pathlib import Path
from datetime import datetime,timezone
import csv,hashlib,io,json,math,sys

BASE=Path(__file__).resolve().parents[1]
OUT=BASE/'audit/auc_endpoint_derived'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def parsed(b):return list(csv.DictReader(io.StringIO(b.decode('utf-8-sig'))))
def write_new(p,b):
    if isinstance(b,str):b=b.encode('utf-8')
    if p.exists():
        if p.read_bytes()!=b:raise RuntimeError('Refuse to overwrite differing existing output '+str(p))
    else:p.write_bytes(b)
def dump(p,x):write_new(p,json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def ps_quote(s):return "'"+str(s).replace("'","''")+"'"

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    proofpath=BASE/'audit/global_failure_diagnosis.json';proof=read(proofpath)
    assert proof['nonfinite_or_out_of_range_rows']==1 and proof['arrays_verified_by_diagnosis']==1
    p=proof['invalid_rows'][0];r=p['row']
    assert p['exact_auc_numerator']==p['exact_auc_denominator']>0 and p['exact_rank_auc']==1.
    assert p['raw_export_reproduced'] and p['sklearn_recomputed_auc']==1.0000000000000002 and p['excess_above_one_ulps']==1.
    assert p['model_file_sha_matches'] and not p['expected_single_class_na']
    rawpath=BASE/'rerun_summaries/per_attack_auc.csv';raw=rawpath.read_bytes();rawsha=sha(rawpath)
    assert rawsha==proof['input_sha256']
    rows=parsed(raw);assert len(rows)==29302
    invalid=[(i,v) for i,v in enumerate(rows,2) if not math.isfinite(float(v['roc_auc'])) or not 0<=float(v['roc_auc'])<=1]
    assert len(invalid)==1 and invalid[0][0]==p['csv_physical_line']==22168 and invalid[0][1]==r
    receiptpath=(BASE/r['file']).parent/'receipt.json';receipt=read(receiptpath)
    protected=[rawpath,proofpath,receiptpath,BASE/r['file'],BASE/receipt['model_file']]
    before={str(path):sha(path) for path in protected}
    assert before[str(receiptpath)]==p['receipt_sha256']
    assert before[str(BASE/r['file'])]==p['score_file_sha256']==r['file_sha256']
    assert before[str(BASE/receipt['model_file'])]==p['model_sha256']
    lines=raw.splitlines(keepends=True);assert len(lines)==len(rows)+1
    old=lines[22168-1];token=b',1.0000000000000002,'
    assert old.count(token)==1
    lines[22168-1]=old.replace(token,b',1.0,',1)
    derived=b''.join(lines);derived_rows=parsed(derived)
    assert len(derived_rows)==len(rows)
    differences=[];unchanged_rows=0;comparisons=0
    for line,(a,b) in enumerate(zip(rows,derived_rows),2):
        assert list(a)==list(b)
        fields=[]
        for field in a:
            comparisons+=1
            if a[field]!=b[field]:fields.append(dict(field=field,raw_value=a[field],derived_value=b[field]))
        if fields:differences.append(dict(csv_line=line,changes=fields))
        else:unchanged_rows+=1
    assert differences==[dict(csv_line=22168,changes=[dict(field='roc_auc',raw_value='1.0000000000000002',derived_value='1.0')])]
    assert unchanged_rows==29301
    assert sum(a==b for a,b in zip(raw.splitlines(keepends=True),derived.splitlines(keepends=True)))==29302
    assert sum(v['status']=='NUMERIC_DIFFERENCE' for v in derived_rows)==sum(v['status']=='NUMERIC_DIFFERENCE' for v in rows)==644
    assert all(math.isfinite(float(v['roc_auc'])) and 0<=float(v['roc_auc'])<=1 for v in derived_rows)
    snapshot=OUT/('per_attack_auc.raw.'+rawsha[:16]+'.csv');derivedpath=OUT/'per_attack_auc.integer_u_endpoint.csv'
    write_new(snapshot,raw);write_new(derivedpath,derived)
    dump(OUT/'integer_u_source_proof.json',dict(diagnosis_file=str(proofpath),diagnosis_sha256=sha(proofpath),invalid_row_proof=p,
        provenance='Reuses prior complete single-NPZ integer-U result after fresh exact file/receipt/model SHA binding; no archive value used and no new NPZ array read.'))
    fieldmap=[dict(field=f,raw_value=r[f],derived_value=derived_rows[22168-2][f],equal=r[f]==derived_rows[22168-2][f]) for f in r]
    dump(OUT/'single_row_field_map.json',dict(csv_physical_line=22168,filtered_main_line=22012,field_map=fieldmap,
        changed_field_count=1,changed_field='roc_auc',integer_u_exact_value=1.,
        unchanged_raw_metadata_note='rounded_auc/status/difference_from_archive retain original exported metadata exactly; difference_from_archive therefore still describes raw sklearn AUC, not the derived integer-U field.'))
    with (OUT/'single_row_field_map.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['field','raw_value','derived_value','equal']);writer.writeheader();writer.writerows(fieldmap)
    python=Path(sys.executable)
    commands=[dict(id='independent_recompute_full_scores',long_full_array_check=True,execution_status='NOT_STARTED',
        argv=[str(python),'-B',str(BASE/'scripts/independent_recompute.py'),'--base',str(BASE),'--input',str(derivedpath),'--out-dir',str(OUT/'independent_recompute'),'--scores-dir',str(BASE)]),
        dict(id='fresh_main_stats_partial_families',long_full_array_check=False,execution_status='NOT_STARTED',
        argv=[str(python),'-B',str(BASE/'scripts/fresh_main_stats.py'),'--base',str(BASE),'--input',str(derivedpath),'--out',str(OUT/'fresh_main_stats')])]
    for c in commands:
        c['script_sha256']=sha(c['argv'][2]);c['powershell']='& '+' '.join(ps_quote(v) for v in c['argv'])
        write_new(OUT/(c['id']+'.ps1'),c['powershell']+'\n')
    dump(OUT/'execution_commands.json',dict(created_utc=datetime.now(timezone.utc).isoformat(),status='REVIEWABLE_NOT_EXECUTED',commands=commands,
        require_complete_flag_used=False,strict_original_consumer_guards_unchanged=True))
    after={str(path):sha(path) for path in protected};assert before==after
    receipt_report=dict(created_utc=datetime.now(timezone.utc).isoformat(),status='PASS_EXACTLY_ONE_PROVED_FIELD_DERIVATION_NOT_GLOBAL_VALIDATION',
        derivation_script_sha256=sha(Path(__file__)),raw_input_path=str(rawpath),raw_input_sha256=rawsha,
        raw_snapshot=snapshot.name,raw_snapshot_sha256=sha(snapshot),derived_input=derivedpath.name,derived_input_sha256=sha(derivedpath),
        total_data_rows=29302,unchanged_data_rows=29301,all_field_comparisons=comparisons,changed_rows=1,changed_fields=1,
        physical_lines_byte_identical_including_header=29302,physical_lines_total=29303,differences=differences,
        proof_sha256=sha(OUT/'integer_u_source_proof.json'),single_row_map_sha256=sha(OUT/'single_row_field_map.json'),
        protected_asset_sha256_before=before,protected_asset_sha256_after=after,protected_assets_unchanged=True,
        numeric_difference_status_rows_preserved=644,new_fits=0,new_model_loads=0,new_NPZ_array_reads=0,
        downstream_commands_executed=False,archive_values_used_for_derivation=False,blanket_clipping=False,
        limitations=['Only repairs the exact integer-U endpoint consumer input; it does not validate or change the legacy timing RNG choices.',
            'The 644 preserved wrong-scope legacy timing attempts remain intact; source-selected450 is a separate data population.',
            'CH remains incomplete by40 attack rows/10 missing fits and other protocols remain resource-blocked.',
            'No downstream arithmetic or full-score PASS is implied; original consumers must run on the explicit derived path.'])
    dump(OUT/'derivation_receipt.json',receipt_report)
    write_new(OUT/'README.md','# 有证据的单端点派生输入\n\n仅将物理行22168的roc_auc从1.0000000000000002替换为完整分数整数U证明的1.0。其余29301行字段完全相同，原CSV/receipt/模型/NPZ未改；没有借归档、全局clip或放宽校验。逐字段映射与原始字节快照一并保留。\n\n原row的difference_from_archive等元数据仍逐字保留，代表原sklearn浮点值；派生整数U只进入roc_auc。644条legacy timing数值差异仍保留；此操作不修RNG、不补CH缺40行、不表示全局PASS。\n\nexecution_commands.json与两个PowerShell文件仅为可审查命令，均未执行。完整分数检查请用--scores-dir指向原BASE；fresh_main_stats未加require-complete。\n')
    dump(OUT/'artifact_manifest.json',dict(files=[dict(path=p.name,sha256=sha(p),bytes=p.stat().st_size) for p in sorted(OUT.iterdir()) if p.is_file() and p.name!='artifact_manifest.json']))
    print(json.dumps(dict(status=receipt_report['status'],derived_input=str(derivedpath),derived_sha256=sha(derivedpath),unchanged_rows=unchanged_rows,changed_fields=1,commands_executed=False),indent=2))

if __name__=='__main__':main()
