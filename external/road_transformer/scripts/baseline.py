"""Import unchanged author model; adapt execution, not the network architecture."""
from __future__ import annotations
import hashlib
import importlib
import math
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
VENDOR = Path(os.environ.get('FIDELITY_ROAD_TRANSFORMER_VENDOR_ROOT', ROOT / 'vendor' / 'CAN-AE-Transformer-IDS')).resolve()
UPSTREAM_COMMIT = 'e1177e7656da14aa00ba58ff8848ec48a97bb5a8'


def assert_environment():
    from importlib.metadata import version
    expected = {'torch': '2.7.1', 'numpy': '1.26.4', 'scikit-learn': '1.6.1'}
    actual = {name: version(name).split('+')[0] for name in expected}
    if sys.version_info[:2] != (3, 11) or actual != expected:
        raise RuntimeError(f'Use the isolated R7 Python 3.11 / torch 2.7.1 environment; got {sys.version}, {actual}')


import numpy as np
import torch
from torch.utils.data import Dataset

def verify_vendor():
    manifest = json.loads((ROOT / 'upstream_manifest.json').read_text(encoding='utf-8'))
    for name, digest in manifest['files'].items():
        path = VENDOR / name
        if not path.is_file() or sha256(path) != digest:
            raise RuntimeError(f'Fetch the fixed upstream dependency first; missing or changed: {path}')
    return manifest


def load_upstream():
    """Import only after explicit use; data preparation never executes author code."""
    verify_vendor()
    for name in ('new_trainer', 'dataPreprocess'):
        if name in sys.modules and Path(sys.modules[name].__file__).resolve() != VENDOR / (name + '.py'):
            raise RuntimeError(f'Conflicting upstream module already loaded: {name}')
    sys.path.insert(0, str(VENDOR))
    return importlib.import_module('new_trainer')


def make_config(device='cuda', window=15, classes=7):
    return SimpleNamespace(
        mode='cb', payload_size=8, dout_mess=10, d_model=10, nhead=10,
        tse=True, pad_size=window, window_size=window,
        max_time_position=10000, num_layers=6, gran=1e-7, log_e=2,
        classes_num=classes, device=torch.device(device),
    )


def make_model(device='cuda'):
    upstream = load_upstream()
    config = make_config(device)
    # Original forward references this global; no vendor edit is required.
    upstream.config = config
    return upstream.TransformerPredictor(config).to(config.device)


def make_time_table():
    # Preserve author's float32 tensor construction and sine/cosine computation.
    pe = torch.tensor([[p / (10000.0 ** (i // 2 * 2.0 / 10))
                        for i in range(10)] for p in range(10000)])
    pe[:, 0::2] = np.sin(pe[:, 0::2])
    pe[:, 1::2] = np.cos(pe[:, 1::2])
    return pe


def time_features(timestamps):
    ts = np.asarray(timestamps, dtype=np.float32)
    if not np.isfinite(ts).all() or (ts < 0).any():
        raise ValueError('Timestamps must be finite nonnegative recording-relative seconds')
    indices = np.fromiter((round(math.log(round(float(t) / 1e-7) + 1, 2))
                           for t in ts.flat), dtype=np.int64).reshape(ts.shape)
    if indices.min() < 0 or indices.max() >= 10000:
        raise ValueError('Time embedding index out of range')
    return make_time_table()[torch.from_numpy(indices)], indices


class WindowDataset(Dataset):
    def __init__(self, arrays, split):
        self.header = torch.tensor(arrays[f'{split}_header'], dtype=torch.float32)
        self.payload = torch.tensor(arrays[f'{split}_payload'], dtype=torch.float32)
        self.labels = torch.tensor(arrays[f'{split}_labels'], dtype=torch.long)
        self.time, self.time_indices = time_features(arrays[f'{split}_timestamps'])
        self.mask = torch.zeros((len(self.labels), 15), dtype=torch.bool)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return self.header[i], self.payload[i], self.mask[i], self.time[i], self.labels[i]


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()
