"""Support objective copied from OpticalRun.loss in the sealed v10 experiment."""
import math
import numpy as np
import torch
from . import structure

DOM = ('F1_original', 'F2_original', 'F1_perturbed', 'F2_perturbed', 'D_seen_original', 'H_seen_original')
ORIG = DOM[:2]

class SupportLoss:
    def loss(self,v,step,only_terms=False):
        hs=[];rs=[];zs=[];offsets={}
        for k,d in self.data.items():
            n=len(d['p']);idx=(np.arange(8)+8*(step-1))%n
            ts=torch.tensor(idx,device=self.dev)
            offsets[k]=ts
            hs.append(d['h'][ts]);rs.append(d['ref'][ts]);zs.append(self.zero_t[k][ts])
        h=torch.cat(hs)
        y=self.w.differentiable(h,v) if v is not None else self.model.decoder2(h)*math.pi
        chunks=y.split(8);main=0.;pen=0.
        for k,q,p,z in zip(DOM,chunks,rs,zs):
            d=self.data[k];idx=offsets[k];e=q-p;ez=z-p
            j=(1-e.cos()).mean();m=torch.atan2(e.sin(),e.cos()).abs().mean()
            zj=(1-ez.cos()).mean();zm=torch.atan2(ez.sin(),ez.cos()).abs().mean()
            if k in ORIG:
                profile,c=structure.torch_terms(q,p,d['lines'][idx],d['valid'][idx])
                base=self.zero[k]
                main+=.5*(.30*j/max(base['J'],1e-6)+.45*profile/max(base['E_profile'],1e-6)+.25*c/max(base['E_contrast'],1e-6))
            caps=[(m,zm)] if k in ORIG else [(j,zj),(m,zm)]
            for a,b in caps:
                limit=b*(1 if k.endswith('perturbed') else 1.01)
                pen+=torch.relu(a-limit)/limit.clamp_min(1e-6)
        return main if only_terms else main+pen
