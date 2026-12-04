"""Measured single-mode forward model and normalized detector metrics from v10."""
import numpy as np

def intensity(obj,probe):
    far=np.fft.fft2(np.asarray(obj,dtype='c16')*probe,axes=(-2,-1),norm='ortho')
    return np.fft.fftshift(abs(far)**2,axes=(-2,-1))


def shape(x):
    x=np.asarray(x,dtype='f8')
    n=x.sum((-1,-2),keepdims=True)
    if not (np.isfinite(x).all() and (n>0).all() and (x>=0).all()):
        raise ValueError('Invalid detector frame')
    return x/n


def residual(obs,sim):
    d=shape(sim)-shape(obs)
    tv=.5*abs(d).sum((-1,-2))
    hell=np.sqrt(.5*((np.sqrt(shape(sim))-np.sqrt(shape(obs)))**2).sum((-1,-2)))
    return tv,hell,d
