import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import random
import sys
import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.cache/matplotlib'))

def read_config(path='configs/base.yaml'):
    return yaml.safe_load((ROOT / path).read_text())

def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temp.replace(path)

def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()

def object_hash(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()

def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_default_dtype(torch.float32)
    torch.set_num_threads(8)
    # Not every MPS backward operation is deterministic; do not promise bitwise reruns.
    torch.use_deterministic_algorithms(True, warn_only=True)

def select_device(name):
    if name == 'mps' and not torch.backends.mps.is_available():
        raise RuntimeError('MPS requested but unavailable. Check execution permission/build; no silent CPU fallback.')
    if name == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable.')
    if os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK') == '1':
        raise RuntimeError('Disable PYTORCH_ENABLE_MPS_FALLBACK for this explicitly recorded device run.')
    return torch.device(name)

def synchronize(device):
    if device.type == 'mps': torch.mps.synchronize()
    if device.type == 'cuda': torch.cuda.synchronize()

def environment(device):
    packages = ['torch','numpy','scipy','scikit-image','matplotlib','PyYAML']
    return {'python': sys.version, 'executable': sys.executable, 'platform': platform.platform(),
            'machine': platform.machine(), 'device': str(device), 'dtype': 'float32',
            'versions': {n: importlib.metadata.version(n) for n in packages},
            'mps_built': torch.backends.mps.is_built(), 'mps_available': torch.backends.mps.is_available(),
            'cuda_available': torch.cuda.is_available(),
            'reproducibility': 'Seeds and epoch-boundary RNG states recorded; MPS bitwise reproducibility not guaranteed.'}
