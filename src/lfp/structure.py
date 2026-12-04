"""Reference-only line placement. Score and fit use the same circular observables."""
import numpy as np
import torch

GRID = (10,18,26,32,38,46,54)
OFF = np.arange(-8,9)
LEFT = slice(1,4)
RIGHT = slice(13,16)


def wrap(x):
    return np.arctan2(np.sin(x),np.cos(x))


def cm(x):
    return np.arctan2(np.sin(x).mean(-1),np.cos(x).mean(-1))


def contrast(x):
    return wrap(cm(x[...,RIGHT])-cm(x[...,LEFT]))


def line_bank():
    ys,xs=[],[]
    for vertical in (False,True):
        for fixed in GRID:
            for center in range(9,55):
                a=np.full(17,fixed)
                b=center+OFF
                y,x=(b,a) if vertical else (a,b)
                ys.append(y)
                xs.append(x)
    return np.array(ys),np.array(xs)


def locations(ref):
    ref=np.asarray(ref,dtype='f8').reshape(-1,64,64)
    yy,xx=line_bank()
    centers=np.stack((yy[:,8],xx[:,8]),axis=1)
    grid=np.array([(j,i) for j in GRID for i in GRID])
    bg_off=np.arange(-4,5)
    by=grid[:,0,None,None]+bg_off[None,:,None]
    bx=grid[:,1,None,None]+bg_off[None,None,:]
    lines=[];ok=[];backs=[]
    for image in ref:
        vals=np.abs(contrast(image[yy,xx]))
        edge=int(np.argmax(vals))
        eligible=np.flatnonzero((np.max(np.abs(centers-centers[edge]),axis=1)>=12)&(vals>=.05))
        local=int(eligible[np.argmin(np.abs(vals[eligible]-np.median(vals[eligible])))]) if len(eligible) else edge
        lines.append(yy[[edge,local]]*64+xx[[edge,local]])
        ok.append([bool(vals[edge]>=.10),bool(len(eligible))])
        phase=image[by,bx]
        flattest=np.argmax(abs(np.exp(1j*phase).mean(axis=(1,2))))
        backs.append((by[flattest]*64+bx[flattest]).ravel())
    return {'lines':np.array(lines),'valid':np.array(ok),'background':np.array(backs)}


def traces(phase,roi):
    p=np.asarray(phase,dtype='f8').reshape(-1,4096)
    return p[np.arange(len(p))[:,None,None],roi['lines']]


def avg_roi(value,mask):
    n=mask.sum(1)
    if not n.any():
        return None
    return float(((value*mask).sum(1)[n>0]/n[n>0]).mean())


def score(pred,ref,roi):
    q=traces(pred,roi)
    r=traces(ref,roi)
    ok=roi['valid']
    c0,c1=contrast(r),contrast(q)
    diff=wrap(q-cm(q[...,LEFT])[...,None]-r+cm(r[...,LEFT])[...,None])
    ce=abs(wrap(c1-c0)); pe=abs(diff).mean(-1)
    # +/- one sample around each integer position, divided by two for rad/pixel.
    slope=lambda arr:wrap(arr[:,0,4:15]-arr[:,0,2:13])*.5*np.sign(c0[:,0,None])
    s0,s1=slope(r),slope(q)
    a=s0.argmax(1);b=s1.argmax(1)
    refpeak=s0.max(1)
    loc=ok[:,0]&(refpeak>=.05)&(a>0)&(a<10)
    hit=loc&(s1.max(1)>=np.maximum(.05,.30*refpeak))
    offset=abs(b-a)
    bg=roi['background']
    idx=np.arange(len(q))[:,None]
    back=abs(wrap(np.asarray(pred).reshape(-1,4096)[idx,bg]-np.asarray(ref).reshape(-1,4096)[idx,bg]))
    signed=avg_roi(c1*np.sign(c0),ok);strength=avg_roi(abs(c0),ok)
    return dict(E_profile=avg_roi(pe,ok),E_contrast=avg_roi(ce,ok),
        profile_edge=float(pe[ok[:,0],0].mean()) if ok[:,0].any() else None,
        profile_local=float(pe[ok[:,1],1].mean()) if ok[:,1].any() else None,
        reference_contrast_rad=strength,pred_abs_contrast_rad=avg_roi(abs(c1),ok),
        signed_contrast_ratio=signed/strength if strength else None,
        correct_sign_fraction=avg_roi((c0*c1>0).astype(float),ok),
        valid_edge=int(ok[:,0].sum()),valid_local=int(ok[:,1].sum()),frames=len(q),
        bg_MAE=float(back.mean()),boundary_reference=int(loc.sum()),boundary_missing=int((loc&~hit).sum()),
        boundary_offset_detected=float(offset[hit].mean()) if hit.any() else None,
        boundary_penalized_px=float(np.where(hit,offset,11)[loc].mean()) if loc.any() else None)


def torch_terms(pred, ref, lines, mask):
    def get(x):
        value=x.flatten(1).gather(1,lines.flatten(1)).reshape_as(lines)
        left=torch.atan2(value[...,LEFT].sin().mean(-1),value[...,LEFT].cos().mean(-1))
        right=torch.atan2(value[...,RIGHT].sin().mean(-1),value[...,RIGHT].cos().mean(-1))
        return value-left[...,None],right-left

    def err(x):
        return torch.atan2(x.sin(),x.cos()).abs()

    def pool(v):
        den=mask.sum(1)
        return ((v*mask).sum(1)/den.clamp_min(1)).sum()/(den>0).sum().clamp_min(1)

    a,c=get(pred);b,d=get(ref)
    return pool(err(a-b).mean(-1)),pool(err(c-d))
