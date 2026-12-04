import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from .common import ROOT, object_hash

class CachedDataset(Dataset):
    def __init__(self, config, split):
        if split not in ('train', 'dev', 'diagnostic'):
            raise ValueError('This stage exposes only training/development data; adaptation and test are sealed.')
        self.cache = ROOT / config['data']['cache_dir']
        self.meta = json.loads((self.cache/'manifest.json').read_text())
        expected = object_hash({'data': config['data'], 'split': config['split'], 'seed': config['seed']})
        if self.meta['config_hash'] != expected: raise RuntimeError('Stale preprocessing/split cache')
        arrays_split = 'train' if split == 'diagnostic' else split
        self.x = np.load(self.cache/f'{arrays_split}_x.npy', mmap_mode='r', allow_pickle=False)
        self.a = np.load(self.cache/f'{arrays_split}_amp.npy', mmap_mode='r', allow_pickle=False)
        self.p = np.load(self.cache/f'{arrays_split}_phase.npy', mmap_mode='r', allow_pickle=False)
        self.ids = np.load(self.cache/f'{arrays_split}_indices.npy', allow_pickle=False)
        self.rows = np.arange(len(self.x))
        if split == 'diagnostic': self.rows = np.asarray(self.meta['diagnostic_rows'])

    def __len__(self): return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        return tuple(torch.from_numpy(np.array(x[row], dtype=np.float32, copy=True))[None]
                     for x in (self.x, self.a, self.p))

def loader(dataset, config, shuffle=False, generator=None):
    return DataLoader(dataset, batch_size=config['train']['batch_size'], shuffle=shuffle,
                      num_workers=0, drop_last=False, generator=generator)
