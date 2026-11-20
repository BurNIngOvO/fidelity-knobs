"""Read-only proof for the four explicitly reviewed endpoints in one frozen CSV."""
from pathlib import Path
from datetime import datetime, timezone
import csv
import hashlib
import io
import json
import math
import numpy as np

BASE = Path(__file__).resolve().parents[1]
RAW_SHA = '0784c3bc8a7e1047ffa5f9aa82bd606d3ff1ba583df3d945a68f09cee9bcd863'
EXPECTED = {
    ('main_grid', 'K4_L0.25_main8', '789'): '5fc883c6ac055e2b5c7734946835ae6cfedd07a8828c6ea14fa330f70c17bc17',
    ('R2_fine_sweep', 'fine_K4_L0.2', '456'): 'd65a9c2dc6dafce0caa677765a32005be726b713067a35b5a378121a2a3c6d40',
    ('R2_fine_sweep', 'fine_K4_L0.2', '123'): 'e5e211e5187ad64d1410db1b05a2fa10ddd0b45b1490913fa5eb91f01ff0d623',
    ('R2_fine_sweep', 'fine_K4_L0.05', '1024'): 'cf437dcc8ba82631f66dde98625d52033462dda390d65c00d4f945b2efa5bcc8',
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def array_sha(value):
    a = np.ascontiguousarray(value)
    return sha(str((a.shape, str(a.dtype))).encode() + a.tobytes())


def bound_path(name):
    path = (BASE / name).resolve()
    path.relative_to(BASE)
    return path


def main():
    raw = BASE / 'rerun_summaries/per_attack_auc.csv'
    content = raw.read_bytes()
    if sha(content) != RAW_SHA:
        raise ValueError('Frozen input changed; this proof has no authority for another CSV')
    rows = list(csv.DictReader(io.StringIO(content.decode('utf-8-sig'))))
    invalid = [r for r in rows if not math.isfinite(float(r['roc_auc'])) or not 0 <= float(r['roc_auc']) <= 1]
    observed = [(r['campaign'], r['tag'], r['seed']) for r in invalid]
    if len(observed) != 4 or set(observed) != set(EXPECTED):
        raise ValueError('Unreviewed invalid row identities')
    proofs = []
    for r in invalid:
        ident = (r['campaign'], r['tag'], r['seed'])
        if (r['dataset'], r['probe'], r['attack'], r['knob']) != ('car_hacking', 'payload_pct', 'DoS', '4'):
            raise ValueError('Endpoint identity mismatch')
        if float(r['roc_auc']) != math.nextafter(1.0, math.inf):
            raise ValueError('Endpoint value is not the reviewed one ULP above one')
        score = bound_path(r['file'])
        score_bytes = score.read_bytes()
        if sha(score_bytes) != r['file_sha256'] or sha(score_bytes) != EXPECTED[ident] or len(score_bytes) != int(r['bytes']):
            raise ValueError('Score file identity mismatch')
        receipt_path = score.parent / 'receipt.json'
        rb = receipt_path.read_bytes()
        receipt = json.loads(rb.decode('utf-8-sig'))
        attacks = [a for a in receipt['attacks'] if a['attack'] == 'DoS']
        if len(attacks) != 1:
            raise ValueError('Ambiguous receipt attack')
        a = attacks[0]
        for k in ('dataset', 'probe', 'seed', 'attack', 'tag', 'campaign', 'knob', 'level', 'roc_auc', 'file', 'file_sha256', 'score_sha256', 'label_sha256', 'frames', 'positives', 'negatives', 'bytes'):
            if k in ('level', 'roc_auc'):
                equal = float(a[k]) == float(r[k])
            else:
                equal = str(a[k]) == r[k]
            if not equal:
                raise ValueError('Receipt field mismatch: ' + k)
        model = bound_path(receipt['model_file'])
        model_hash = file_sha(model)
        if model_hash != receipt['model_sha256']:
            raise ValueError('Model byte identity mismatch')
        with np.load(io.BytesIO(score_bytes), allow_pickle=False) as z:
            if set(z.files) != {'y_true', 'score'}:
                raise ValueError('Unexpected score-container members')
            y, s = z['y_true'], z['score']
        if y.ndim != 1 or s.ndim != 1 or y.shape != s.shape or not np.isfinite(s).all() or not np.isin(y, [0, 1]).all():
            raise ValueError('Complete array dimensions/values invalid')
        if array_sha(y) != r['label_sha256'] or array_sha(s) != r['score_sha256']:
            raise ValueError('Complete array checksum mismatch')
        n1, n0 = int((y == 1).sum()), int((y == 0).sum())
        if not n1 or not n0 or len(y) != int(r['frames']) or n1 != int(r['positives']) or n0 != int(r['negatives']):
            raise ValueError('Frame/positive/negative counts mismatch')
        test = receipt['identity']['tests']['DoS']
        if test['frames'] != len(y) or test['positive_frames'] != n1:
            raise ValueError('Producer test identity counts mismatch')
        max_negative, min_positive = float(s[y == 0].max()), float(s[y == 1].min())
        if not max_negative < min_positive:
            raise ValueError('Strict complete separation not proved; no endpoint derivation authorized')
        # Every positive-negative pair is correctly ordered, with no cross-class
        # ties. Python integers therefore prove U=n1*n0 exactly, without a
        # floating-point rank sum or any numeric tolerance.
        denominator = n1 * n0
        proofs.append(dict(status='PASS_EXACT_INTEGER_U_BY_COMPLETE_SEPARATION', row=r,
            frames=len(y), positives=n1, negatives=n0, min_positive=min_positive,
            max_negative=max_negative, integer_u_numerator=denominator,
            integer_u_denominator=denominator, exact_auc='1/1', derived_value_if_separately_authorized='1.0',
            score_file_sha256=sha(score_bytes), receipt_path=str(receipt_path), receipt_sha256=sha(rb),
            model_path=str(model), model_sha256=model_hash, producer_test_identity=test,
            raw_test_dataset_rehashed=False, complete_arrays_read=True,
            separation_implies_no_cross_class_ties=True, numeric_tolerance_used=False))
        if sha(receipt_path.read_bytes()) != sha(rb) or file_sha(score) != EXPECTED[ident] or file_sha(model) != model_hash:
            raise ValueError('Bound asset changed during proof')
    if raw.read_bytes() != content:
        raise ValueError('Raw input changed during proof')
    now = datetime.now(timezone.utc)
    out = BASE / 'audit/live_status_checks' / now.strftime('%Y%m%dT%H%M%S%fZ_exact_endpoint_preflight')
    out.mkdir(parents=True, exist_ok=False)
    report = dict(status='PASS_FOUR_REVIEWED_EXACT_ENDPOINT_PROOFS_NO_DERIVED_INPUT_WRITTEN',
        snapshot_utc=now.isoformat(), input_path=str(raw), input_sha256=RAW_SHA,
        rows=len(rows), invalid_rows=4, previously_proved_main_rows=1, newly_observed_fine_rows=3,
        proofs=proofs, source_path=str(Path(__file__).resolve()), source_sha256=file_sha(Path(__file__)),
        frozen_finalizer_sha256=file_sha(BASE/'scripts/finalize_source_selected_delivery.py'),
        frozen_finalizer_single_endpoint_gate_requires_new_review=True,
        no_blanket_clipping=True, raw_scores_receipts_models_unchanged=True,
        original_finalizer_or_plan_modified=False, derived_csv_written=False, new_fits=0,
        full_protocol_validated=False)
    (out/'exact_endpoint_preflight.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    text = ('# 新增fine端点完整数组证明\n\n'
        f'固定raw CSV：{len(rows)}行，SHA `{RAW_SHA}`。4个严格越界值均为1.0000000000000002，其中旧main1行、新fine3行。\n\n'
        '逐文件和完整score/label数组SHA、模型字节SHA、receipt及帧数核对通过。全部完整数组满足最大负类分数严格小于最小正类分数；无跨类ties，'
        '因此每一个正负样本对均正确排序，整数U精确等于n_positive×n_negative，真实AUC为1/1。证明没有使用浮点容差或截断。'
        '原始测试CSV没有在本次重新hash，测试身份沿用绑定生产回执；完整标签SHA及计数另已核对。\n\n'
        '本次仅写旁挂证明，不改raw/receipt/模型/分数，不生成派生CSV，不改任何科学参数或已封最终化器。'
        '旧最终化器只允许旧1行，将对新增3行拒绝；需在剩余联合网格结束、冻结最终raw后，对所有越界身份逐项复审并证明，再使用另版派生消费者。'
        '本证明不提前授权未来不同CSV或不同越界行，不代表全协议完整分数验收完成。\n\n'
        '证据：exact_endpoint_preflight.json（逐行原始字段、完整文件/数组/模型哈希、整数U和阈值）。新增fit=0。\n')
    (out/'exact_endpoint_preflight.md').write_text(text,encoding='utf-8')
    print(json.dumps(dict(status=report['status'],report=str(out/'exact_endpoint_preflight.md'),json=str(out/'exact_endpoint_preflight.json'),new_fits=0),ensure_ascii=False))


if __name__ == '__main__':
    main()
