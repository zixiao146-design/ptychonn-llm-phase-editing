"""Replay the fixed rule's first five phase-decoder updates using support frames alone."""
import argparse
import json
import math
from pathlib import Path
import sys
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reproduce.forward import ROOT, get_json, read_arrays, read_state
from reproduce.tables import BASES, compare, read_csv
from src.lfp import structure
from src.lfp.support_loss import DOM, ORIG, SupportLoss
from src.model import PtychoNN


def replay(base, device):
    folder = ROOT / 'assets/lfp'
    spec = get_json(folder / 'inference.json')[base]
    protocol = get_json(folder / 'support' / (base + '.json'))
    initial = read_state(folder / spec['file'], spec['sha256'])
    network = PtychoNN().to(device).eval().requires_grad_(False)
    network.load_state_dict(initial)
    objective = SupportLoss()
    objective.dev, objective.model, objective.zero = device, network, protocol['fit_norms']
    objective.data, objective.zero_t = {}, {}
    for domain in DOM:
        if domain in ORIG:
            data = read_arrays(folder / (domain[:2] + '.npz'))
            x = data['x'][:, None] * np.float32(spec['multiplier'])
            phase = np.angle(data['z'][:, None])
        else:
            data = read_arrays(folder / 'support' / (domain + '.npz'))
            x = data['x_model_units']
            phase = (objective.data[domain[:2] + '_original']['p']
                     if domain.endswith('perturbed') else data['phase'])
        with torch.no_grad():
            feat, zero = [], []
            for offset in range(0, len(x), 32):
                h = network.encoder(torch.from_numpy(x[offset:offset+32]).to(device))
                feat.append(h)
                zero.append(network.decoder2(h) * math.pi)
        record = {'p':phase, 'ref':torch.from_numpy(phase).to(device), 'h':torch.cat(feat)}
        if domain in ORIG:
            roi = structure.locations(phase)
            record.update(roi=roi, lines=torch.as_tensor(roi['lines'],device=device),
                          valid=torch.as_tensor(roi['valid'],device=device))
        objective.data[domain] = record
        objective.zero_t[domain] = torch.cat(zero)
    network.decoder2.requires_grad_(True)
    optimizer = torch.optim.Adam(network.decoder2.parameters(), lr=protocol['phase_lr'])
    for step in range(1,6):
        optimizer.zero_grad(set_to_none=True)
        loss = objective.loss(None,step)
        loss.backward()
        optimizer.step()
    if not all(torch.equal(param.cpu(), initial[name]) for name,param in network.state_dict().items() if not name.startswith('decoder2.')):
        raise ValueError('A frozen parameter changed')
    raw = next(r for r in read_csv(ROOT/'evidence/lfp/actions.csv')
               if r['base']==base and r['method']=='rule' and int(r['turn'])==1)
    absolute = []
    measured = {}
    with torch.inference_mode():
        for domain in ORIG:
            record = objective.data[domain]
            pred = torch.cat([network.decoder2(h)*math.pi for h in record['h'].split(32)]).cpu().numpy()
            scores = structure.score(pred, record['p'], record['roi'])
            measured[domain] = {k:scores[k] for k in ('E_profile','E_contrast')}
            for key,value in measured[domain].items():
                absolute.append(compare(value,raw[domain+'_'+key],(base,domain,key),2e-5))
    return {'base':base,'updates':5,'learning_rate':protocol['phase_lr'],'scope':'decoder2',
            'trainable_parameters':sum(p.numel() for p in network.parameters() if p.requires_grad),
            'support_metrics':measured,'max_abs_difference':max(absolute)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device',choices=('mps','cpu'),default='cpu')
    parser.add_argument('--base',choices=BASES,default='B_new1')
    args=parser.parse_args()
    if args.device=='mps' and not torch.backends.mps.is_available():
        parser.error('MPS unavailable')
    if args.device=='cpu':
        torch.set_num_threads(min(4,torch.get_num_threads()))
    print(json.dumps(replay(args.base,args.device),indent=2))
