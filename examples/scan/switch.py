"""Verbatim 007 switching function with deployment-only configuration."""
from pathlib import Path
import numpy as np
from scipy import fft
import physics
from common import read,check as require
_cfg=read(Path(__file__).with_name("solver.json"))
P=_cfg["models"]
N=_cfg["sweeps"]
CUTS=(6,12,18)
ORDERS=("R_to_A","A_to_R")

def reconstruct(m, initial, order, cut, snapshots=None):
    """One fused trajectory. Truth and object identity are absent from this interface."""
    require(order in ORDERS and cut in (0, *CUTS, N), "Unexpected schedule")
    x = np.array(initial, dtype=np.complex64, copy=True)
    idx = physics._pixel_indices(m)
    target = fft.ifftshift(np.sqrt(m.intensity), axes=physics.AXES)
    energy = max(float(np.sum(m.intensity, dtype=np.float64)), 1e-12)
    power = abs(m.probe)**2
    rpie = P["rpie"]
    rpie_denom = (1-rpie["alpha"])*power + rpie["alpha"]*float(power.max())
    momentum = P["accelerated"]["momentum"]
    batch_lr = P["accelerated"]["lr"]
    batch_denom = .02*float(m.illumination.max()) + .98*m.illumination
    prev_dx = None
    ny, nx = m.probe.shape
    losses = []
    for sweep in range(1, N+1):
        sequential = (sweep <= cut) == (order == "R_to_A")
        if sequential:
            prev_dx = None
            sse = 0.
            for frame in np.random.default_rng(41900+sweep).permutation(len(m.positions)):
                j,i = m.positions[frame]
                win = x[j:j+ny,i:i+nx]
                wave = fft.fft2(win*m.probe, norm="ortho", workers=1)
                residual, frame_sse = physics._residual(wave, target[frame])
                sse += frame_sse
                correction = np.conj(m.probe)*fft.ifft2(residual, norm="ortho", workers=1)
                win += rpie["lr"]*correction/rpie_denom
        else:
            if prev_dx is None:
                prev_dx = np.zeros_like(x)
            grad, sse = physics._batch(m, x, idx, target)
            direction = grad/batch_denom
            dx = batch_lr*direction + momentum*prev_dx
            x += dx
            prev_dx = dx
        if not np.isfinite(x).all() or not np.isfinite(sse) or np.max(abs(x)) > 1e5:
            raise FloatingPointError(f"nonfinite or unstable object at sweep {sweep}")
        losses.append(float(np.sqrt(sse/energy)))
        if snapshots is not None:
            snapshots.append(x.copy())
    return x, losses
