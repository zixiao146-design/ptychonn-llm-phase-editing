"""Eight gains anchored to immutable PtychoNN phase-head weights.

This module performs no data access or optimization at import time.
"""
import hashlib
import math
import numbers
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

TARGET = 'decoder2.15.weight'
BIAS = 'decoder2.15.bias'


def tensor_digest(tensor):
    a = tensor.detach().cpu().contiguous().numpy()
    h = hashlib.sha256()
    h.update(str(a.dtype).encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())
    return h.hexdigest()


def validate_coefficients(values):
    if not isinstance(values, (list, tuple)) or len(values) != 8:
        raise ValueError('Exactly eight coefficients in a JSON array are required')
    result = []
    for value in values:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
            raise ValueError('Coefficients must be real numbers, not booleans or strings')
        value = float(value)
        if not math.isfinite(value) or not .8 <= value <= 1.2:
            raise ValueError('Coefficient must be finite and in [0.8, 1.2]')
        result.append(value)
    return result


def coefficient_key(values):
    return hashlib.sha256(np.asarray(validate_coefficients(values), dtype=np.float32).tobytes()).hexdigest()


class PhaseEditor:
    def __init__(self, core_model):
        self.model = core_model
        self.model.verify_structure()
        layer = self.model.get_submodule('decoder2.15')
        if not isinstance(layer, nn.Conv2d) or layer is not self.model.decoder2[15]:
            raise ValueError('Unexpected actual phase output layer')
        state = self.model.state_dict()
        if tuple(state[TARGET].shape) != (1, 64, 3, 3) or tuple(state[BIAS].shape) != (1,):
            raise ValueError('Unexpected target tensor shape')
        self._base = {k: v.detach().cpu().clone() for k, v in state.items()}
        self.base_digests = {k: tensor_digest(v) for k, v in self._base.items()}
        for p in self.model.parameters(): p.requires_grad_(False)
        self.model.eval()

    def base_weight(self):
        return self._base[TARGET].clone()

    def base_bias(self):
        return self._base[BIAS].clone()

    def restore(self):
        self.model.load_state_dict(self._base)

    def apply(self, coefficients):
        # Validate before any mutation. Every candidate is calculated from W0.
        values = validate_coefficients(coefficients)
        layer = self.model.get_submodule('decoder2.15')
        gains = torch.tensor(values, dtype=torch.float32, device=layer.weight.device).repeat_interleave(8)
        new_weight = self._base[TARGET].to(layer.weight.device) * gains.reshape(1, 64, 1, 1)
        with torch.no_grad(): layer.weight.copy_(new_weight)
        current = self.model.state_dict()
        untouched = all(tensor_digest(v) == self.base_digests[k] for k, v in current.items() if k != TARGET)
        if not untouched: raise RuntimeError('A noneditable tensor changed')
        delta = current[TARGET].detach().cpu() - self._base[TARGET]
        return {'coefficients': values, 'coefficient_content_key': coefficient_key(values),
                'base_target_sha256': self.base_digests[TARGET], 'target_sha256': tensor_digest(current[TARGET]),
                'bias_sha256': tensor_digest(current[BIAS]), 'noneditable_tensors_unchanged': untouched,
                'changed_target_elements': int(torch.count_nonzero(delta)),
                'target_delta_max_abs': float(delta.abs().max()), 'target_delta_l2': float(delta.norm())}


def grouped_responses(core_model, scaled_input, base_weight):
    """One full base forward + eight bias-free group convolutions; do not rescale input here."""
    captured = []
    handle = core_model.get_submodule('decoder2.15').register_forward_pre_hook(
        lambda module, args: captured.append(args[0]))
    try:
        with torch.no_grad():
            amplitude, phase = core_model(scaled_input)
            h = captured[0]
            w = base_weight.to(h.device)
            responses = torch.cat([F.conv2d(h[:, g*8:(g+1)*8], w[:, g*8:(g+1)*8],
                                           bias=None, padding=1) for g in range(8)], dim=1)
    finally:
        handle.remove()
    return amplitude.detach(), phase.detach(), responses.detach()


def phase_from_responses(responses, coefficients, base_bias):
    """Differentiable only with respect to coefficients when R and b0 are detached."""
    if responses.ndim != 4 or responses.shape[1] != 8 or coefficients.numel() != 8:
        raise ValueError('Expected responses [N,8,H,W] and eight coefficients')
    bias = torch.as_tensor(base_bias, dtype=responses.dtype, device=responses.device).reshape(1, 1, 1, 1)
    logits = (responses * coefficients.reshape(1, 8, 1, 1)).sum(dim=1, keepdim=True) + bias
    return math.pi * torch.tanh(logits)
