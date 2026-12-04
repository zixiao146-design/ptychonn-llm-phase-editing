"""Public inference interface. One initial field, one frozen trajectory."""
from pathlib import Path
import time

import numpy as np
from scipy import fft

from common import arrhash, check, count_fft, read
import physics
import switch

CFG = read(Path(__file__).with_name("solver.json"))


def solve(m, method, init):
    x0 = physics.initialize(m,init)
    spec = CFG["models"][method]
    rec = dict(init=init,initial_sha256=arrhash(x0))
    started = time.perf_counter()
    with count_fft(fft) as ops:
        try:
            if method in ("R_to_A_12","A_to_R_12"):
                x,losses = switch.reconstruct(m,x0,spec["order"],spec["cut"])
            else:
                if spec["kind"]=="expr":
                    import grammar
                    x,trace = grammar.reconstruct(m,x0,spec,CFG["sweeps"])
                else:
                    x,trace = physics.reconstruct(m,x0,spec,CFG["sweeps"])
                losses = [v["amplitude_residual_rel"] for v in trace]
            if not np.isfinite(x).all() or not np.isfinite(losses).all():
                raise FloatingPointError("Nonfinite result")
        except ArithmeticError as exc:
            x = None
            rec.update(status="failed",reason=str(exc))
        else:
            check(x.dtype==np.complex64 and len(losses)==24 and ops=={"forward":864,"adjoint":864},
                  "Wrong precision, sweep count or frame budget")
            rec.update(status="ok",estimate_sha256=arrhash(x),preupdate_amplitude_residual=losses)
    rec.update(seconds=time.perf_counter()-started,fft=ops)
    return x,rec
