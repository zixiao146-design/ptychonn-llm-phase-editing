import numpy as np
import physics

def measurement(path):
    with np.load(path,allow_pickle=False) as f:
        required={'intensity','probe','positions','shape'}
        if not required.issubset(f.files) or set(f.files)-required-{'illumination','mask'}:
            raise ValueError('Expected intensity, probe, positions, shape; optional illumination and mask')
        i=f['intensity'];p=f['probe'];pos=f['positions'];shape=f['shape']
        if shape.shape!=(2,) or shape.dtype.kind not in 'iu' or min(shape)<1:raise ValueError('Invalid integer object shape')
        if i.ndim!=3 or i.size==0 or i.dtype.kind not in 'fiu' or not np.isfinite(i).all() or i.min()<0:raise ValueError('Invalid measured intensities')
        if p.ndim!=2 or p.dtype.kind!='c' or p.shape!=i.shape[1:] or not np.isfinite(p).all() or not np.any(p):
            raise ValueError('Expected finite nonzero calibrated complex probe on the detector grid')
        if pos.shape!=(len(i),2) or pos.dtype.kind not in 'iu' or not len(pos) or (pos<0).any():
            raise ValueError('Expected one integer top-left coordinate per frame')
        if np.any(pos>shape-np.array(p.shape)):raise ValueError('Probe footprint outside object')
        p=np.asarray(p,dtype=np.complex64);i=np.asarray(i,dtype=np.float32)
        if not (np.isfinite(p).all() and np.isfinite(i).all()):raise ValueError('Input exceeds single precision range')
        shape=tuple(map(int,shape));pos=pos.astype(np.int64)
        illumination=np.zeros(shape,np.float32);power=abs(p)**2
        for y,x in pos:illumination[y:y+p.shape[0],x:x+p.shape[1]]+=power
        if not np.isfinite(illumination).all() or illumination.max()<=0:raise ValueError('Invalid probe illumination')
        if 'illumination' in f and (f['illumination'].shape!=shape or not np.allclose(f['illumination'],illumination,rtol=1e-6,atol=1e-12)):
            raise ValueError('Declared illumination differs from supplied probe and scan')
        mask=illumination>=.08*illumination.max()
        if 'mask' in f and not np.array_equal(f['mask'],mask):raise ValueError('Mask differs from frozen illumination rule')
    return physics.Measurement(i,p,pos,shape,illumination,mask)
