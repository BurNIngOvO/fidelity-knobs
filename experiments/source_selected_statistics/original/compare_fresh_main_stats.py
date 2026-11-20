"""Trace completed fresh main-grid statistics to frozen archive and paper cells.

Standard library only. This comparison never completes an inferential family.
Fresh raw-score statistics and archived four-decimal-AUC statistics are distinct
populations: exact differences are descriptive, never a reproduction failure.
"""
from __future__ import annotations
import argparse, collections, csv, datetime, hashlib, json, math, pathlib, re

BASE=pathlib.Path(__file__).resolve().parents[1]
FIELDS=['n_seeds','auc0_mean','auc_level_mean','mean_delta','sd_delta','ci95_lo','ci95_hi',
        'p_t','p_w','q_t','q_w','reject_t','reject_w','tost_p','equivalent_tost','test_status','conclusion']

def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def readj(p):return json.loads(pathlib.Path(p).read_text(encoding='utf-8-sig'))
def writej(p,x):
    p=pathlib.Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def readcsv(p):
    with pathlib.Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def writecsv(p,rows):
    p=pathlib.Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    fields=list(dict.fromkeys(k for r in rows for k in r)) or ['status']
    with p.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        w.writerows({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in r.items()} for r in rows)
def parsed(v):
    if v in ['',None]:return None
    if isinstance(v,str) and v.lower() in ['true','false']:return v.lower()=='true'
    try:return float(v)
    except (ValueError,TypeError):return v
def key(r):return (r['dataset'],int(r['knob']),float(r['level']),r.get('baseline',r.get('probe')),r.get('attack',''))
def endpoint_id(r):return f"{r['dataset']}|K{int(r['knob'])}|{float(r['level']):g}|{r.get('baseline',r.get('probe'))}|macro"
def compare_fields(new,old,fields=FIELDS,conclusion_comparable=True):
    row={};changed=[];decision=[]
    for field in fields:
        a=new.get(field);b=parsed(old.get(field));row['new_'+field]=a;row['historical_'+field]=b
        comparable=conclusion_comparable or field!='conclusion'
        row[field+'_comparable']=comparable
        row[field+'_exact_equal']=a==b if comparable else None
        if isinstance(a,(int,float)) and not isinstance(a,bool) and isinstance(b,(int,float)) and not isinstance(b,bool):
            row[field+'_signed_difference']=a-b
        if comparable and a!=b:
            changed.append(field)
            if field in ['reject_t','reject_w','equivalent_tost','test_status','conclusion']:decision.append(field)
    row.update(changed_fields=changed,inferential_decision_changed_fields=decision,
        comparison_status='EXACT_VALUES_EQUAL' if not changed else 'DESCRIPTIVE_DIFFERENCES_REVIEW',
        precision_interpretation='Fresh uses raw per-attack AUC; historical main-grid inference used recorded four-decimal AUC. Exact differences are reported without a new tolerance or failure classification.')
    return row

def archived_cell(old,f):
    endpoint=f['levels']==[1.]
    suffix='' if f['exploratory'] else '_L1' if endpoint else '_ALL'
    r=dict(old)
    for target,source in [('q_t','p_t_bh'+suffix),('reject_t','sig_t_bh'+suffix)]:
        r[target]=old.get(source)
    if f['kind']=='macro' and not f['exploratory']:
        r.update(q_w=old.get('p_w_bh'+suffix),reject_w=old.get('sig_w_bh'+suffix))
    return r

def display_compare(value,display):
    """Only the paper's literal rounding/inequality convention; no tolerance."""
    if value is None:return dict(status='UNAVAILABLE_OR_DESCRIPTIVE_BLANK')
    text=display.strip().replace('$','').replace(r'\,','').replace(' ','')
    if text in ['--','D','NR']:return dict(status='NOT_A_NUMERIC_DISPLAY')
    power=re.fullmatch(r'<10\^\{(-?\d+)\}',text)
    if power:return dict(status='MATCH_DISPLAY' if value<10**int(power.group(1)) else 'DISPLAY_CHANGED_REVIEW',rule='literal strict paper inequality')
    threshold=re.fullmatch(r'<([0-9.]+)',text)
    if threshold:return dict(status='MATCH_DISPLAY' if value<float(threshold.group(1)) else 'DISPLAY_CHANGED_REVIEW',rule='literal strict paper inequality')
    number=re.fullmatch(r'[+-]?\d+\.(\d+)',text)
    if number:
        digits=len(number.group(1));rendered=format(value,('+' if text.startswith('+') else '')+f'.{digits}f')
        return dict(status='MATCH_DISPLAY' if rendered==text else 'DISPLAY_CHANGED_REVIEW',new_at_original_display_precision=rendered,rule=f'original {digits} decimal display')
    return dict(status='NOT_PARSED_NO_CLAIM',rule='No heuristic interpretation of unparsed prose/LaTeX')

def compare(base=BASE,stats_path=None,out=None,population='FRESH_NEW_RESULT'):
    base=pathlib.Path(base);stats_path=pathlib.Path(stats_path or base/'audit/fresh_main_stats/fresh_significance_families.json')
    out=pathlib.Path(out or base/'audit/fresh_main_stats/comparison');out.mkdir(parents=True,exist_ok=True)
    stats=readj(stats_path);sources=[stats_path,pathlib.Path(__file__)]
    snapshots=list((base/'audit/fresh_main_stats/reference_snapshots').glob('significance_grid_v4.*.json'))
    if len(snapshots)!=1:raise RuntimeError('Require one unambiguous frozen significance reference')
    signature_path=snapshots[0];archive=readj(signature_path);sources.append(signature_path)
    endpoint_path=base/'archived_reference/supplementary/endpoint_comparisons.csv'
    grid_path=base/'archived_reference/supplementary/main_grid_comparisons.csv'
    endpoint=readcsv(endpoint_path);grid=readcsv(grid_path);sources += [endpoint_path,grid_path]
    claims_path=base/'audit/claim_to_result.csv';claims=readcsv(claims_path);sources.append(claims_path)
    families=[f for f in stats['families'] if f['constant_policy']=='sd_zero']
    family_by_name={f['family']:f for f in families};complete_cells={};family_rows=[];family_summaries=[]
    old_lookup={}
    for f in families:
        group=archive['road_exploratory'] if f['exploratory'] else archive['single_knob'][f['dataset']]
        block='cells' if f['kind']=='macro' else 'per_attack_cells'
        old={(key(r)):(i,r) for i,r in enumerate(group[block]) if float(r['level']) in f['levels']}
        old_lookup[f['family']]=old
        summary=dict(family=f['family'],fresh_family_status=f['status'],comparison_status='WITHHELD_INCOMPLETE_FAMILY',
            fresh_member_cells=len(f.get('cells',[])),historical_member_cells=len(old),fresh_finite_t_p_values=f.get('finite_t_p_values'),
            historical_finite_t_p_values=sum(r.get('p_t') is not None for i,r in old.values()))
        if f['status']!='PASS':
            family_rows.append(dict(family=f['family'],comparison_status='WITHHELD_INCOMPLETE_OR_UNVALIDATED_FAMILY',fresh_family_status=f['status']))
            family_summaries.append(summary);continue
        summary['comparison_status']='COMPARED_DESCRIPTIVELY'
        for new in f['cells']:
            complete_cells[f['family'],key(new)]=new
            pair=old.get(key(new));index,previous=pair if pair else (None,{})
            prefix='road_exploratory' if f['exploratory'] else f"single_knob.{f['dataset']}"
            row=dict(family=f['family'],dataset=new['dataset'],knob=new['knob'],level=new['level'],probe=new['baseline'],attack=new.get('attack',''),
                historical_file=signature_path.relative_to(base).as_posix(),historical_json_pointer=f'{prefix}.{block}[{index}]' if pair else 'MISSING',
                historical_reference_cell_present=pair is not None,source_population=population)
            if pair:
                # The archived endpoint conclusion is L1 even in its ALL cell;
                # do not relabel it as an ALL-family conclusion.
                comparable=f['levels']==[1.] or new['level']!=1.
                row.update(compare_fields(new,archived_cell(previous,f),conclusion_comparable=comparable))
                if not comparable:row['conclusion_scope_note']='Stored endpoint conclusion uses L1 BH; this fresh row uses ALL BH. Both original values retained, conclusion difference not asserted.'
            else:row['comparison_status']='HISTORICAL_CELL_ABSENT_ELIGIBILITY_OR_POPULATION_CHANGE'
            family_rows.append(row)
        family_summaries.append(summary)
    table_rows=[];table_lookup={}
    for label,path,old_rows in [('endpoint',endpoint_path,endpoint),('main_grid',grid_path,grid)]:
        for line,old in enumerate(old_rows,2):
            ds=old['dataset'];level=float(old['level']);scope='L1' if label=='endpoint' else 'ALL'
            name=f'{ds}/eligible/macro/{scope}/sd_zero';f=family_by_name[name]
            new=complete_cells.get((name,key(old)))
            row=dict(table=label,id=old['id'],dataset=ds,knob=int(old['knob']),level=level,probe=old['baseline'],family=name,
                historical_csv_file=path.relative_to(base).as_posix(),historical_csv_line=line,source_population=population,
                comparison_status='WITHHELD_INCOMPLETE_FAMILY' if f['status']!='PASS' else 'NOT_MEMBER_OF_FRESH_ELIGIBLE_FAMILY' if new is None else 'COMPARED_DESCRIPTIVELY')
            if new:
                mapped=dict(old,q_t=old.get('p_t_bh_'+scope),q_w=old.get('p_w_bh_L1') if scope=='L1' else None)
                available=[field for field in ['n_seeds','mean_delta','ci95_lo','ci95_hi','p_t','p_w','q_t','q_w','test_status'] if field in mapped and not (scope=='ALL' and field=='q_w')]
                row.update(compare_fields(new,mapped,available))
            table_rows.append(row);table_lookup[label,line]=(old,row,new)
    claim_rows=[];claims_by_endpoint=collections.defaultdict(list)
    for claim in claims:
        label='endpoint' if claim['result_file'].endswith('/endpoint_comparisons.csv') else 'main_grid' if claim['result_file'].endswith('/main_grid_comparisons.csv') else None
        if label is None:continue
        match=re.search(r'CSV line (\d+)',claim['field_or_rows'])
        if not match:continue
        line=int(match.group(1));old,table,new=table_lookup[label,line]
        claims_by_endpoint[old['id']].append(dict(claim_id=claim['claim_id'],document=claim['document'],manuscript_file=claim['manuscript_file'],line_1based=claim['line_1based']))
        manuscript=base/claim['manuscript_file'];source_lines=manuscript.read_text(encoding='utf-8-sig').splitlines() if manuscript.exists() else []
        source_line=int(claim['line_1based']);anchor=source_lines[source_line-1] if 0<source_line<=len(source_lines) else ''
        field_match=re.search(r'column=([A-Za-z0-9_]+)',claim['field_or_rows'])
        field=field_match.group(1) if field_match else claim['field_or_rows'].rsplit(';',1)[-1].strip()
        source_ok=sha(base/claim['result_file'])==claim['source_sha256']
        row=dict(claim_id=claim['claim_id'],document=claim['document'],manuscript_file=claim['manuscript_file'],manuscript_line_1based=source_line,
            manuscript_source_sha256=sha(manuscript) if manuscript.exists() else None,claim_text_at_exact_source_line=claim['original_claim_tex'].strip() in anchor,
            original_claim_tex=claim['original_claim_tex'],displayed_value=claim['displayed_value'],claimed_source_field=field,
            endpoint_id=old['id'],historical_file=claim['result_file'],historical_pointer=claim['field_or_rows'],historical_source_hash_matches=source_ok,
            historical_value=parsed(old.get(field)),new_value=new.get(field) if new else None,family=table['family'],
            comparison_status=table['comparison_status'] if source_ok else 'REFERENCE_DRIFT_NO_CLAIM_COMPARISON',source_population=population)
        if new and source_ok:
            row['display_check']=display_compare(new.get(field),claim['displayed_value'])
            row['new_minus_historical_value']=new[field]-float(old[field]) if isinstance(new.get(field),(int,float)) and old.get(field) else None
            # Supplement endpoint rows display mean, CI and both adjusted tests.
            columns=claim['original_claim_tex'].split('&')
            if claim['document']=='supplement' and len(columns)==8:
                displays={'mean_delta':columns[3].strip(),'q_t':columns[5].strip(),'q_w':columns[6].strip()}
                bounds=re.findall(r'[+-]?\d+\.\d+',columns[4])
                if len(bounds)==2:displays.update(ci95_lo=bounds[0],ci95_hi=bounds[1])
                row['paper_statistical_displays']={k:dict(literal=v,**display_compare(new.get(k),v)) for k,v in displays.items()}
            # Explicit p/q prose in the existing reply's PayloadIDS claim.
            if claim['document']=='reply' and 'Wilcoxon test gives' in claim['original_claim_tex']:
                text=claim['original_claim_tex'];items={}
                for metric,pattern in [('p_t',r'paired\s+\$t\$-test\s+\$p=([^$]+)\$'),('p_w',r'Wilcoxon test gives\s+\$p=([^$]+)\$')]:
                    m=re.search(pattern,text)
                    if m:items[metric]=m.group(1)
                qs=re.findall(r'endpoint BH\s+\$q=([^$]+)\$',text)
                if len(qs)==2:items.update(q_t=qs[0],q_w=qs[1])
                row['paper_statistical_displays']={k:dict(literal=v,**display_compare(new.get(k),v)) for k,v in items.items()}
        claim_rows.append(row)
    headline_rows=[]
    for index,old in enumerate(archive['headline_cells']):
        name=f"{old['dataset']}/eligible/macro/L1/sd_zero";new=complete_cells.get((name,key(old)))
        row=dict(historical_headline_index=index,historical_json_pointer=f'headline_cells[{index}]',historical_file=signature_path.relative_to(base).as_posix(),
            endpoint_id=endpoint_id(old),family=name,linked_current_claims=claims_by_endpoint.get(endpoint_id(old),[]),
            role='Historical headline selection; current paper occurrences are identified only by explicit claim pointers',
            comparison_status='WITHHELD_INCOMPLETE_FAMILY' if family_by_name[name]['status']!='PASS' else 'NOT_MEMBER_OF_FRESH_ELIGIBLE_FAMILY' if new is None else 'COMPARED_DESCRIPTIVELY',source_population=population)
        if new:row.update(compare_fields(new,archived_cell(old,family_by_name[name])))
        headline_rows.append(row)
    # Counts actually stated in the frozen main text, with literal anchor checks.
    main_path=base/'archived_reference/submission_sources/main_30.9.tex';main_lines=main_path.read_text(encoding='utf-8-sig').splitlines();sources.append(main_path)
    count_rows=[]
    def count_claim(anchor,claim_id,name,claimed,select):
        hits=[i for i,line in enumerate(main_lines,1) if anchor in line];f=family_by_name[name]
        values=select(f['cells']) if f['status']=='PASS' else None
        count_rows.append(dict(claim_id=claim_id,manuscript_file=main_path.relative_to(base).as_posix(),manuscript_line_1based=hits[0] if len(hits)==1 else None,
            literal_anchor=anchor,anchor_unique=len(hits)==1,family=name,claimed_historical_count=claimed,new_count=values,
            comparison_status='WITHHELD_INCOMPLETE_FAMILY' if values is None else 'COUNT_UNCHANGED' if values==claimed else 'COUNT_CHANGED_AUTHOR_REVIEW',
            source_population=population))
    for ds,n in [('car_hacking',16),('mirgu',17),('road',9)]:
        count_claim('Endpoint families contain 16, 17 and 9',f'MAIN_ENDPOINT_FINITE_FAMILY_{ds}',f'{ds}/eligible/macro/L1/sd_zero',n,lambda cells:sum(r['p_t'] is not None for r in cells))
    name='road/exploratory/per_attack/L1/sd_zero'
    count_claim('all 110 nonconstant probe--knob--attack endpoint comparisons','MAIN_ROAD_EXPLORATORY_FINITE_FAMILY',name,110,lambda cells:sum(r['p_t'] is not None for r in cells))
    for k,positive,below in [(1,9,8),(3,5,4)]:
        count_claim('nine positive K1 changes and five positive K3 changes',f'MAIN_ROAD_K{k}_POSITIVE_BH',name,positive,lambda cells,k=k:sum(r['knob']==k and r['mean_delta']>0 and r.get('reject_t',False) for r in cells))
        count_claim('eight and four, respectively, involve below-threshold probes',f'MAIN_ROAD_K{k}_POSITIVE_BH_NEAR_RANDOM',name,below,lambda cells,k=k:sum(r['knob']==k and r['mean_delta']>0 and r.get('reject_t',False) and r['near_random'] for r in cells))
    writecsv(out/'fresh_to_historical_significance.csv',family_rows)
    writecsv(out/'fresh_to_historical_tables.csv',table_rows)
    writecsv(out/'fresh_claim_statistical_trace.csv',claim_rows)
    writecsv(out/'fresh_headline_statistical_differences.csv',headline_rows)
    writecsv(out/'fresh_paper_statistical_counts.csv',count_rows)
    report=dict(status='COMPARISON_COMPLETE' if all(f['status']=='PASS' for f in families) else 'INCOMPLETE_FAMILIES_WITHHELD',
        population=population,updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),complete_primary_families=sum(f['status']=='PASS' for f in families),expected_primary_families=len(families),
        compared_significance_cells=sum(r.get('historical_reference_cell_present',False) for r in family_rows),
        endpoint_rows=len(endpoint),main_grid_table_rows=len(grid),claim_pointers=len(claim_rows),historical_headline_cells=len(headline_rows),paper_count_claims=len(count_rows),
        family_summaries=family_summaries,precision_policy='No tolerance applied to new-vs-historical differences. Exact numeric deltas and categorical changes are descriptive; raw vs recorded-four-decimal AUC inputs are declared. Paper display checks use only its literal digits or strict inequality.',
        incomplete_policy='No inference or inference comparison from an incomplete/unvalidated original family; no archive observations fill new results.',
        manuscript_change_policy='No manuscript changes or scientific-policy adoption; changed test status, rejection, conclusion or literal paper display requires author review.',
        source_identity={str(p.relative_to(base)) if p.is_relative_to(base) else str(p):sha(p) for p in sources},output_root=str(out))
    writej(out/'summary.json',report);writej(out/'fresh_statistical_claim_trace.json',dict(summary=report,claims=claim_rows,headlines=headline_rows,paper_counts=count_rows))
    return report

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--base',type=pathlib.Path,default=BASE);ap.add_argument('--stats',type=pathlib.Path);ap.add_argument('--out',type=pathlib.Path);args=ap.parse_args()
    print(json.dumps(compare(args.base.resolve(),args.stats,args.out),ensure_ascii=False),flush=True)

if __name__=='__main__':main()
