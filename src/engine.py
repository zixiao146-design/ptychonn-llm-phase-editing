import json
import time
from pathlib import Path
import numpy as np
import torch
from .metrics import Accumulator, losses
from .common import synchronize, write_json

def evaluate(model, batches, device, scale):
    model.eval()
    acc=Accumulator(scale)
    with torch.inference_mode():
        for x,a,p in batches:
            x,a,p=[v.to(device) for v in (x,a,p)]
            pa,pp=model(x)
            acc.update(pa,pp,a,p)
    return acc.result()

def mean_predictor(dataset):
    # Arithmetic amplitude / circular phase image mean from actual base-training samples only.
    a=np.zeros((1,64,64),dtype=np.float64);cos=np.zeros_like(a);sin=np.zeros_like(a)
    for i in range(len(dataset)):
        _,ai,pi=dataset[i];ai=ai.numpy();pi=pi.numpy()
        a+=ai;cos+=np.cos(pi);sin+=np.sin(pi)
    return (a/len(dataset)).astype(np.float32),np.arctan2(sin,cos).astype(np.float32)

def evaluate_mean(mean_amp,mean_phase,batches,scale):
    acc=Accumulator(scale)
    for _,a,p in batches:
        acc.update(np.broadcast_to(mean_amp,a.shape),np.broadcast_to(mean_phase,p.shape),a,p)
    return acc.result()

def cpu_state_dict(model):
    return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}

def atomic_torch_save(obj,path):
    path=Path(path);temp=path.with_suffix(path.suffix+'.tmp')
    torch.save(obj,temp);temp.replace(path)

def append_event(path,event):
    with Path(path).open('a') as f:
        f.write(json.dumps(event,allow_nan=False)+'\n')
    print(json.dumps(event,allow_nan=False),flush=True)

def training_epoch(model,batches,device,optimizer,cfg):
    model.train()
    totals=np.zeros(3,dtype=np.float64);n=0;gradient_max=0.0
    synchronize(device);start=time.perf_counter()
    for x,a,p in batches:
        x,a,p=[v.to(device) for v in (x,a,p)]
        optimizer.zero_grad(set_to_none=True)
        pa,pp=model(x);loss,la,lp=losses(pa,pp,a,p,cfg)
        if not torch.isfinite(loss): raise FloatingPointError('Nonfinite training loss')
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['gradient_clip_norm'],error_if_nonfinite=True)
        gradient_max=max(gradient_max,float(norm))
        optimizer.step()
        count=x.shape[0];totals+=np.array([loss.item(),la.item(),lp.item()])*count;n+=count
    synchronize(device)
    return {'samples':n,'loss':float(totals[0]/n),'amplitude_loss':float(totals[1]/n),'phase_periodic_loss':float(totals[2]/n),
            'gradient_norm_max_before_clip':gradient_max,'seconds':time.perf_counter()-start}
