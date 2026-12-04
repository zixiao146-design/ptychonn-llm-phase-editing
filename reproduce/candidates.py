"""Replay archived fit/selection cohorts or obtain fit feedback for a supplied proposal."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reproduce.forward import ROOT, get_json, infer, read_arrays, read_state, standard_score
from reproduce.tables import FORMAL_KEYS, compare, read_csv
from src.edit_space import PhaseEditor
from src.model import PtychoNN


def score(editor, cohort, coefficients, cfg, device):
    effect = editor.apply(coefficients)
    amplitude, phase = infer(editor.model, cohort['noisy'], cfg['input_multiplier'], device)
    return standard_score(amplitude, phase, cohort, cfg['amplitude_scale']), effect


def replay(run, editor, cfg, device):
    assets = ROOT / 'assets/formal'
    evidence = ROOT / 'evidence/formal'
    records = [r for r in read_csv(evidence / 'all_candidates.csv') if r['run_id'] == run]
    fit = read_arrays(assets / (run.lower() + '_fit.npz'))
    gains = {'frozen': [1.] * 8}
    errors = []
    for row in records:
        if row['legal'] != 'True':
            continue
        key = f"{row['method']}_{int(row['round']):02}"
        gains[key] = [float(row[f'a{i}']) for i in range(1, 9)]
        if row['evaluated'] == 'True':
            actual, _ = score(editor, fit, gains[key], cfg, device)
            errors.extend(compare(actual[k], row[k], (run,key,'fit',k), 1e-6) for k in FORMAL_KEYS)

    selection = read_arrays(assets / (run.lower() + '_selection.npz'))
    if set(fit['sample_ids']).intersection(selection['sample_ids']):
        raise ValueError('Shared sample ID across fit and selection')
    scores = {}
    candidates = defaultdict(list)
    archive = get_json(evidence / 'selected.json')
    options = [r for r in read_csv(evidence / 'all_selection_scores.csv') if r['run_id'] == run]
    for row in options:
        key = row['candidate_id']
        if key not in scores:
            scores[key], _ = score(editor, selection, gains[key], cfg, device)
        errors.extend(compare(scores[key][k], row[k], (run,key,'selection',k), 1e-6) for k in FORMAL_KEYS)
        order = -1 if key == 'frozen' else int(key.split('_')[1])
        candidates[row['method']].append((scores[key]['phase_one_minus_cos'], order, key))
    chosen = {}
    for method, pool in candidates.items():
        value, _, key = min(pool)
        record = archive[f'{run}/{method}']
        effect = editor.apply(gains[key])
        if key != record['candidate_id'] or effect['target_sha256'] != record['target_digest']:
            raise ValueError(f'Changed selected state for {run}/{method}')
        chosen[method] = {'id':key, 'selection_J':value, 'weight_sha256':effect['target_sha256']}
    return {'run':run, 'fit_proposals':len(records), 'selection_records':len(options),
            'selected':chosen, 'max_abs_difference':max(errors)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', choices=('all','R1','R2','R3'), default='R1')
    parser.add_argument('--device', choices=('mps','cpu'), default='cpu')
    parser.add_argument('--gains', type=float, nargs=8, help='Score a new vector only on the specified fit region')
    args = parser.parse_args()
    if args.device == 'mps' and not torch.backends.mps.is_available():
        parser.error('MPS unavailable')
    if args.device == 'cpu':
        torch.set_num_threads(min(4, torch.get_num_threads()))
    assets = ROOT / 'assets/formal'
    cfg = get_json(assets / 'inference.json')
    model = PtychoNN().to(args.device)
    model.load_state_dict(read_state(assets / 'base.pth', cfg['base_sha256']))
    editor = PhaseEditor(model)
    if args.gains is not None:
        if args.run == 'all':
            parser.error('Choose one isolated repeat for feedback')
        fit = read_arrays(assets / (args.run.lower() + '_fit.npz'))
        metrics, effect = score(editor, fit, args.gains, cfg, args.device)
        result = {'run':args.run, 'domain':'fit', 'metrics':metrics, 'effect':effect}
    else:
        runs = ('R1','R2','R3') if args.run == 'all' else (args.run,)
        result = [replay(run,editor,cfg,args.device) for run in runs]
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
