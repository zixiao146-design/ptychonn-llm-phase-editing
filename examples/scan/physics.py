"""Public numerical functions extracted verbatim from R2."""
from dataclasses import dataclass
import math
import numpy as np
from scipy import fft
AXES = (-2, -1)

@dataclass(frozen=True)
class Measurement:
    intensity: np.ndarray
    probe: np.ndarray
    positions: np.ndarray
    shape: tuple
    illumination: np.ndarray
    mask: np.ndarray


def initialize(measurement,seed):
    rng=np.random.default_rng(np.random.SeedSequence([int(seed),53]))
    amp=1+rng.normal(0,.03,measurement.shape)
    return (amp*np.exp(1j*rng.normal(0,.08,measurement.shape))).astype(np.complex64)


def _pixel_indices(m):
    ny,nx=m.probe.shape
    y,x=np.indices((ny,nx))
    pos=m.positions[:,None,None,:]
    return (pos[...,0]+y)*m.shape[1]+pos[...,1]+x


def _field(m,obj,idx):
    return fft.fft2(obj.ravel()[idx]*m.probe,axes=AXES,norm='ortho',workers=1)


def forward(m,obj):
    return fft.fftshift(_field(m,obj,_pixel_indices(m)),axes=AXES)


def predict(m,obj):
    return np.square(abs(forward(m,obj)))


def _scatter(m,idx,values):
    idx=idx.ravel()
    v=values.ravel()
    n=math.prod(m.shape)
    return (np.bincount(idx,v.real,minlength=n)+1j*np.bincount(idx,v.imag,minlength=n)).reshape(m.shape).astype(np.complex64)


def _adjoint(m,idx,unshifted_wave):
    exits=fft.ifft2(unshifted_wave,axes=AXES,norm='ortho',workers=1)
    return _scatter(m,idx,np.conj(m.probe)*exits)


def _residual(wave,target_amp):
    modulus=abs(wave)
    phase=np.divide(wave,modulus,out=np.ones_like(wave),where=modulus>1e-12)
    err=target_amp-modulus
    return err*phase,float(np.sum(err**2,dtype=np.float64))


def _batch(m,x,idx,target):
    w=_field(m,x,idx)
    res,sse=_residual(w,target)
    return _adjoint(m,idx,res),sse


def validate(spec):
    kind=spec.get('kind')
    fields={'epie':{'lr'},'rpie':{'lr','alpha'},'adam':{'lr'},'accelerated':{'lr','momentum'},
            'rule':{'lr','precond','history','gate','beta','floor'}}
    if kind not in fields or set(spec)!=(fields[kind]|{'kind'}):
        raise ValueError('Invalid fields or kind')
    bounds={'lr':(.001,3.),'alpha':(.001,1.),'beta':(0.,.99),'floor':(.001,.95),'momentum':(0.,.99)}
    for key,(lo,hi) in bounds.items():
        if key in spec and (type(spec[key]) not in (float,int) or not lo<=spec[key]<=hi):
            raise ValueError(f'Invalid numeric field {key}')
    if kind=='rule':
        for key,vals in [('precond',('energy','sqrt','global')),('history',('none','momentum','secant')),('gate',('none','alignment','residual'))]:
            if spec[key] not in vals:raise ValueError(f'Invalid operator {key}')


def _direction(g,illum,maximum,spec):
    floor=spec['floor'];exponent={'energy':1.,'sqrt':.5,'global':0.}[spec['precond']]
    return g/(maximum*((1-floor)*(illum/maximum)+floor)**exponent)


def _rule_update(d,prev_d,prev_dx,sse,prev_sse,spec):
    eta=spec['lr'];beta=spec['beta']
    if prev_d is None:return eta*d
    gate=spec['gate']
    if gate=='alignment':
        cos=np.real(np.conj(prev_d)*d)/np.maximum(abs(prev_d)*abs(d),1e-12)
        weight=1+.5*np.clip(cos,-1,1)
    elif gate=='residual':
        weight=np.clip(np.sqrt(sse/max(prev_sse,1e-18)),.5,1.5)
    else:weight=1.
    if spec['history']=='momentum':
        return weight*(eta*d+beta*prev_dx)
    if spec['history']=='secant':
        # Scalar Barzilai-Borwein inverse curvature in preconditioned
        # coordinates, safeguarded and blended with unit scale.
        y=prev_d-d
        den=float(np.vdot(y,y).real)
        bb=float(np.vdot(prev_dx,y).real)/max(den,1e-18)
        scale=np.clip(bb,.25,4.) if bb>0 else 1.
        return weight*eta*((1-beta)+beta*scale)*d
    return weight*eta*d


def reconstruct(m,initial,spec,epochs):
    """No truth or target identity. One complete forward+adjoint scan per epoch.

    Queue order for sequential methods is fixed across samples and methods.
    Objective is 0.5 * sum (|F(Px)| - sqrt(I))^2, no per-frame rescaling.
    All trace errors are accumulated pre-update detector-domain diagnostics.
    """
    validate(spec)
    if not isinstance(epochs,int) or epochs<1:raise ValueError('Expected positive epoch count')
    x=np.array(initial,dtype=np.complex64,copy=True)
    if x.shape!=m.shape:raise ValueError('Invalid initialization shape')
    idx=_pixel_indices(m);target=fft.ifftshift(np.sqrt(m.intensity),axes=AXES)
    amplitude_energy=max(float(np.sum(m.intensity,dtype=np.float64)),1e-12)
    illum=m.illumination;maximum=float(illum.max())
    kind=spec['kind'];eta=spec['lr'];trace=[]
    prev_d=None;prev_dx=np.zeros_like(x);prev_sse=None
    first=np.zeros_like(x);second=np.zeros(x.shape,np.float32)
    power=abs(m.probe)**2
    alpha=spec.get('alpha',1)
    denom=(1-alpha)*power+alpha*float(power.max())
    for t in range(1,epochs+1):
        if kind in ('epie','rpie'):
            sse=0.
            order=np.random.default_rng(41900+t).permutation(len(m.positions))
            for frame in order:
                j,i=m.positions[frame];ny,nx=m.probe.shape
                win=x[j:j+ny,i:i+nx]
                w=fft.fft2(win*m.probe,norm='ortho',workers=1)
                res,energy=_residual(w,target[frame])
                sse+=energy
                correction=np.conj(m.probe)*fft.ifft2(res,norm='ortho',workers=1)
                win+=eta*correction/denom
        else:
            g,sse=_batch(m,x,idx,target)
            if kind=='adam':
                d=g/maximum
                first=.9*first+.1*d
                second=.999*second+.001*abs(d)**2
                dx=eta*(first/(1-.9**t))/(np.sqrt(second/(1-.999**t))+1e-8)
            elif kind=='accelerated':
                d=g/(.02*maximum+.98*illum)
                dx=eta*d+spec['momentum']*prev_dx
            else:
                d=_direction(g,illum,maximum,spec)
                dx=_rule_update(d,prev_d,prev_dx,sse,prev_sse,spec)
            x+=dx
            prev_d=d;prev_dx=dx;prev_sse=sse
        if not np.isfinite(x).all() or not np.isfinite(sse) or np.max(abs(x))>1e5:
            raise FloatingPointError(f'nonfinite or unstable object at epoch {t}')
        trace.append(dict(epoch=t,amplitude_residual_rel=float(np.sqrt(sse/amplitude_energy)),
                          forward_frames=len(m.positions),adjoint_frames=len(m.positions)))
    return x,trace
