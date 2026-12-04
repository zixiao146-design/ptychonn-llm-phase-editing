"""Shared provenance, cache and evaluation helpers for the fixed editing pilot."""
import json
import time
from pathlib import Path
import numpy as np
import torch
from .common import ROOT, read_config, sha256, object_hash, write_json, synchronize, select_device
from .model import PtychoNN
from .base_r1 import FixedInputScale, input_multiplier
from .metrics import Accumulator
from .edit_space import PhaseEditor, grouped_responses, phase_from_responses, tensor_digest
from .engine import cpu_state_dict, atomic_torch_save

CONFIG = 'configs/editing_pilot_r1.yaml'
IMPLEMENTATIONS = ['src/model.py', 'src/base_r1.py', 'src/metrics.py', 'src/edit_space.py', 'src/edit_pilot.py', 'src/edit_data.py']


def read_json(path):
    return json.loads(Path(path).read_text())


def setup(require_lock=False):
    cfg = read_config(CONFIG); out = ROOT / cfg['run_dir']
    if require_lock:
        lock = read_json(out / 'locked_protocol.json')
        if lock['configuration'] != cfg: raise RuntimeError('Locked configuration changed')
        for name, expected in lock['implementation_sha256'].items():
            if sha256(ROOT / name) != expected: raise RuntimeError(f'Locked implementation changed: {name}')
    base = read_config(cfg['base_config'])
    meta = read_json(ROOT / base['data']['cache_dir'] / 'manifest.json')
    checkpoint = ROOT / cfg['base_checkpoint']
    if sha256(checkpoint) != cfg['base_sha256']: raise RuntimeError('Wrong base checkpoint')
    if object_hash({'data': base['data'], 'split': base['split'], 'seed': base['seed']}) != meta['config_hash']:
        raise RuntimeError('Base config/cache mismatch')
    gain = input_multiplier(base, meta)
    if gain != 14135.9765625 or meta['scales']['amplitude_divisor'] != 0.17559166699647905:
        raise RuntimeError('Unexpected scales')
    return cfg, out, base, meta


def load_core(cfg, device=None, checkpoint=None):
    device = device or select_device(cfg['device'])
    model = PtychoNN().to(device)
    model.load_state_dict(torch.load(checkpoint or ROOT / cfg['base_checkpoint'], map_location='cpu', weights_only=True))
    model.verify_structure(); model.eval()
    for p in model.parameters(): p.requires_grad_(False)
    return model


def implementation_hashes():
    return {name: sha256(ROOT / name) for name in IMPLEMENTATIONS}


def register_base():
    cfg, out, base, meta = setup()
    checkpoint_meta = read_json(ROOT / 'runs/base_repaired_r1/best_metadata.json')
    if checkpoint_meta['config'] != base: raise RuntimeError('Checkpoint configuration mismatch')
    if sha256(ROOT / base['data']['cache_dir'] / 'manifest.json') != checkpoint_meta['cache_manifest_sha256']:
        raise RuntimeError('Base manifest mismatch')
    for name, expected in meta['cache_sha256'].items():
        if sha256(ROOT / base['data']['cache_dir'] / name) != expected: raise RuntimeError(f'Cache mismatch: {name}')
    for name, expected in checkpoint_meta['source_sha256'].items():
        if name.startswith('src/') and sha256(ROOT / name) != expected: raise RuntimeError(f'Base source changed: {name}')
    bundle = {'checkpoint': cfg['base_checkpoint'], 'checkpoint_sha256': cfg['base_sha256'],
              'config': base, 'config_sha256': sha256(ROOT / cfg['base_config']),
              'input_policy_source': 'src/base_r1.py', 'input_policy_sha256': sha256(ROOT / 'src/base_r1.py'),
              'cache_manifest': str(Path(base['data']['cache_dir']) / 'manifest.json'),
              'cache_manifest_sha256': sha256(ROOT / base['data']['cache_dir'] / 'manifest.json'),
              'scales': meta['scales'], 'evaluation': base['evaluation'],
              'metrics_implementation_sha256': sha256(ROOT / 'src/metrics.py'),
              'original_preprocessing_version': meta['preprocessing_version'],
              'inference_chain': 'C (or C_noisy) -> multiply 14135.9765625 once -> unchanged core -> amplitude * 0.17559166699647905 for reporting',
              'structure': {'target': 'decoder2.15.weight', 'shape': [1,64,3,3], 'total_parameters': 1247074}}
    write_json(out / 'base_bundle.json', bundle)
    return bundle


def metric_arrays(pa, pp, a, p, scale):
    acc = Accumulator(scale)
    for start in range(0, len(a), 32): acc.update(pa[start:start+32], pp[start:start+32], a[start:start+32], p[start:start+32])
    return acc.result()


def full_predict(model, inputs, gain, batch_size=32):
    device = next(model.parameters()).device
    predictor = FixedInputScale(model, gain).eval()
    pa, pp = [], []
    synchronize(device); start = time.perf_counter()
    with torch.inference_mode():
        for offset in range(0, len(inputs), batch_size):
            x = torch.from_numpy(np.array(inputs[offset:offset+batch_size], dtype=np.float32, copy=True)).to(device)
            amp, phase = predictor(x)
            pa.append(amp.cpu().numpy()); pp.append(phase.cpu().numpy())
    synchronize(device)
    return np.concatenate(pa), np.concatenate(pp), time.perf_counter()-start


def assert_predictions(pa, pp, qa, qp, cfg):
    da = float(np.max(np.abs(pa-qa))); dp = float(np.max(np.abs(pp-qp)))
    if da > cfg['tolerance']['amplitude_max_abs_scaled'] or dp > cfg['tolerance']['phase_max_abs_rad']:
        raise RuntimeError(f'Forward consistency failed: amplitude {da}, phase {dp}')
    return {'amplitude_max_abs_scaled': da, 'phase_max_abs_rad': dp}


def build_response_cache(path, inputs, ids, condition, cfg, base, meta):
    path = Path(path)
    if path.exists(): raise RuntimeError(f'Response cache already exists: {path}')
    path.mkdir(parents=True)
    device = select_device(cfg['device']); model = load_core(cfg, device); editor = PhaseEditor(model)
    gain = input_multiplier(base, meta); amps=[]; phases=[]; responses=[]
    synchronize(device); start=time.perf_counter()
    with torch.no_grad():
        for off in range(0, len(inputs), cfg['batch_size']):
            x=torch.from_numpy(np.array(inputs[off:off+cfg['batch_size']], dtype=np.float32, copy=True)).to(device)
            a,p,r=grouped_responses(model,x*gain,editor.base_weight())
            amps.append(a.cpu().numpy());phases.append(p.cpu().numpy());responses.append(r.cpu().numpy())
    synchronize(device); seconds=time.perf_counter()-start
    arrays={'amplitude':np.concatenate(amps),'base_phase':np.concatenate(phases),'responses':np.concatenate(responses),'bias':editor.base_bias().numpy()}
    for name, a in arrays.items():
        if not np.isfinite(a).all(): raise FloatingPointError('Nonfinite cache')
        np.save(path / (name+'.npy'), a)
    record={'base_sha256':cfg['base_sha256'],'base_target_sha256':editor.base_digests['decoder2.15.weight'],
            'sample_ids':np.asarray(ids).tolist(),'sample_ids_content_sha256':tensor_digest(torch.as_tensor(np.asarray(ids))),
            'input_content_sha256':tensor_digest(torch.as_tensor(np.array(inputs, copy=True))),
            'condition':condition,'input_policy':base['input_policy'],'preprocessing_version':meta['preprocessing_version'],
            'base_cache_manifest_sha256':sha256(ROOT / base['data']['cache_dir'] / 'manifest.json'),
            'amplitude_divisor':meta['scales']['amplitude_divisor'],'implementation_sha256':implementation_hashes(),
            'array_sha256':{name:sha256(path/(name+'.npy')) for name in arrays},
            'sample_count':len(inputs),'seconds':seconds,'full_base_forward_samples':len(inputs),
            'group_convolution_sample_groups':len(inputs)*8,'bias_added_per_prediction':1}
    write_json(path/'manifest.json',record)
    return record


def load_response_cache(path, cfg, condition=None):
    path=Path(path); record=read_json(path/'manifest.json')
    if record['base_sha256']!=cfg['base_sha256']:raise RuntimeError('Wrong cache base')
    if condition is not None and record['condition']!=condition:raise RuntimeError('Wrong cache condition')
    for name, expected in record['implementation_sha256'].items():
        if sha256(ROOT/name)!=expected:raise RuntimeError(f'Cache implementation changed: {name}')
    arrays={name:np.load(path/(name+'.npy'),mmap_mode='r',allow_pickle=False) for name in record['array_sha256']}
    for name, expected in record['array_sha256'].items():
        if sha256(path/(name+'.npy'))!=expected:raise RuntimeError('Cache checksum mismatch')
    return arrays, record


def cache_predict(cache, coefficients, device, batch_size=32):
    phase=[]; gains=torch.tensor(coefficients,dtype=torch.float32,device=device)
    synchronize(device); start=time.perf_counter()
    with torch.no_grad():
        for off in range(0,len(cache['amplitude']),batch_size):
            r=torch.tensor(np.array(cache['responses'][off:off+batch_size]),device=device)
            phase.append(phase_from_responses(r,gains,np.array(cache['bias'])).cpu().numpy())
    synchronize(device)
    return np.asarray(cache['amplitude']), np.concatenate(phase), time.perf_counter()-start


def save_candidate(editor, path, effect, cfg):
    path=Path(path);path.mkdir(parents=True,exist_ok=False)
    atomic_torch_save(cpu_state_dict(editor.model),path/'state_dict.pth')
    write_json(path/'inference.json',{'base_sha256':cfg['base_sha256'],'effect':effect,
               'input_policy':read_config(cfg['base_config'])['input_policy'],
               'amplitude_divisor':0.17559166699647905,'evaluation':cfg['evaluation'],
               'noise':cfg['noise'],'checkpoint_sha256':sha256(path/'state_dict.pth')})
