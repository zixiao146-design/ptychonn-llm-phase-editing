"""Fixed reference gauge, all pixels, no fitted amplitude or phase alignment."""
import math
import numpy as np
import torch

def losses(pred_amp, pred_phase, amp, phase, config):
    amplitude = (pred_amp - amp).abs().mean()
    periodic = (1 - torch.cos(pred_phase - phase)).mean()
    total = config['amplitude_loss_weight'] * amplitude + config['phase_loss_weight'] * periodic
    return total, amplitude, periodic

class Accumulator:
    """Float64 CPU accumulation for reporting; all model computation remains FP32."""
    def __init__(self, amplitude_scale):
        self.scale = amplitude_scale
        self.n = self.pixels = 0
        self.phase = self.amp = self.amp_scaled = self.periodic = 0.0
        self.complex_sse = self.reference_energy = self.saturated = 0.0
        self.amp_above_output = 0

    def update(self, pa, pp, a, p):
        pa, pp, a, p = [x.detach().cpu().numpy().astype(np.float64) if torch.is_tensor(x)
                        else np.asarray(x, dtype=np.float64) for x in (pa, pp, a, p)]
        for x in (pa, pp, a, p):
            if not np.isfinite(x).all(): raise FloatingPointError('Nonfinite evaluation tensor')
        delta = np.arctan2(np.sin(pp-p), np.cos(pp-p))
        periodic = 1-np.cos(delta)
        self.n += pa.shape[0]
        self.pixels += pa.size
        self.phase += np.abs(delta).sum()
        self.amp_scaled += np.abs(pa-a).sum()
        self.amp += np.abs(pa-a).sum() * self.scale
        self.periodic += periodic.sum()
        self.complex_sse += ((pa-a)**2 + 2*pa*a*periodic).sum() * self.scale**2
        self.reference_energy += (a*a).sum() * self.scale**2
        self.saturated += (np.abs(pp) > .99*math.pi).sum()
        self.amp_above_output += int((a > 1).sum())

    def result(self):
        if not self.pixels: raise ValueError('Empty evaluation')
        result = {'samples': self.n, 'pixels': self.pixels,
                'phase_circular_mae_rad': self.phase/self.pixels,
                'amplitude_mae': self.amp/self.pixels,
                'amplitude_mae_scaled': self.amp_scaled/self.pixels,
                'phase_one_minus_cos': self.periodic/self.pixels,
                'complex_relative_l2': math.sqrt(self.complex_sse/max(self.reference_energy, 1e-30)),
                'phase_tanh_saturation_fraction': self.saturated/self.pixels,
                'reference_amplitude_above_sigmoid_fraction': self.amp_above_output/self.pixels,
                'mask_coverage': 1.0, 'phase_alignment': 'none', 'amplitude_alignment': 'none'}
        return {k: v.item() if isinstance(v, np.generic) else v for k, v in result.items()}
