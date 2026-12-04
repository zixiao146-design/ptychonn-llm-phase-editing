"""C05 support experiments. No evaluation-domain construction in this module."""
import math
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

from .common import OUT,OLD,ROOT,CFG,DOM,ORIG,BASES,read,save,atomic,ah,sha,frames,locked,npz
from . import optics,structure
from .. import fullphase_v5 as v5,attribution_metrics_v8 as met
from ..journal_agent_v9.engine_weights import WeightMap
from ..common import object_hash


def dump_state(path,state):
    atomic(path,lambda f:torch.save(state,f))


def num(x):
    return float(x.detach().cpu())


def phase_stats(pred,p):
    d=np.asarray(pred,dtype='f8')-p
    return {'J':float((1-np.cos(d)).mean()),'MAE':float(np.abs(structure.wrap(d)).mean())}


def rules(values,zero,controls,rank):
    caps={}
    for dom in DOM:
        pert=dom.endswith('perturbed')
        for name in (('MAE',) if dom in ORIG else ('J','MAE')):
            limit=zero[dom][name]*(1. if pert else 1.01)
            caps[dom+'/'+name]=dict(value=values[dom][name],limit=limit,excess=values[dom][name]-limit)
    stages={}
    for dom in ORIG:
        m=values[dom];z=zero[dom]
        stages[dom]={
            'both_region_profile_improvement':m['E_profile']<z['E_profile']-.0002,
            'beats_degraded_profiles':all(m['E_profile']<controls[k][dom]['E_profile']-.0002 for k in ('constant','mean_map','smooth2')),
            'contrast_error':m['E_contrast']<=z['E_contrast']+.0002 and m['E_contrast']<controls['constant'][dom]['E_contrast']-.0002,
            'signed_retention':m['signed_contrast_ratio']>=.10,
            'valid_reference':m['valid_edge']+m['valid_local']>0,
            'forward_retention':not rank or m['predicted_amp_TV']<=z['predicted_amp_TV']+.005}
    cap_ok=all(v['excess']<=1e-6 for v in caps.values())
    return dict(passes=bool(cap_ok and all(all(x.values()) for x in stages.values())),caps_pass=bool(cap_ok),caps=caps,regions=stages,
                mean_profile=sum(values[k]['E_profile'] for k in ORIG)/2)


class OpticalRun:
    def __init__(self,base,domains=DOM,*,released=False):
        self.base=base
        self.dev=torch.device('mps')
        if not torch.backends.mps.is_available():
            raise RuntimeError('MPS device inaccessible. Run the authorized numerical entry on the host.')
        self.rank=read(OUT/'optics/closure.json')['usable_for_ranking']
        self.probe=np.load(OUT/'optics/probe.npy')
        self.ident=read(OUT/'protocol.json')['bases'][base]
        self.state=v5.load_state(ROOT/self.ident['file'])
        if sha(ROOT/self.ident['file'])!=self.ident['sha256']:
            raise ValueError('Base checkpoint identity changed')
        folder=OLD/'engine_cache/C05'/base
        mapping=read(folder/'mapping.json')
        assert mapping['base_sha256']==self.ident['sha256']
        self.w=WeightMap(self.state,mapping['scales'],self.dev);self.model=self.w.model
        self.data={};self.scale=self.ident['amplitude_scale']
        self.domains=domains
        self.cache_id={}
        for dom in domains:
            x,a,p,ids,boxes=frames(dom,released=released)
            cache=folder/dom;rec=read(cache/'cache.json');key=rec['key']
            expected={'base_sha256':self.ident['sha256'],'domain':dom,'cut':'full_encoder_before_decoder2.0',
                      'input_sha256':ah(x),'reference_amp_sha256':ah(a),'reference_phase_sha256':ah(p),'ids_sha256':object_hash(ids.tolist())}
            if any(key[k]!=v for k,v in expected.items()) or any(sha(cache/(k+'.npy'))!=rec['sha256'][k] for k in ('amp','h')):
                raise ValueError(f'Invalid immutable cache {base}/{dom}')
            self.cache_id[dom]=dict(key=key,files=rec['sha256'])
            h=np.load(cache/'h.npy');amp=np.load(cache/'amp.npy')
            original=dom in (*ORIG,'T_original')
            roi=structure.locations(p) if original else None
            self.data[dom]=dict(x=x,a=a,p=p,ids=ids,boxes=boxes,h=torch.tensor(h,device=self.dev),
                ref=torch.tensor(p,device=self.dev),amp=amp,roi=roi,
                lines=torch.tensor(roi['lines'],device=self.dev) if original else None,
                valid=torch.tensor(roi['valid'],device=self.dev) if original else None)
        self.zero={};self.controls={};self.basepred={}
        if tuple(domains)==DOM:
            self.basepred=self.predict()
            self.zero=self.measure(self.basepred)
            self.zero_t={k:torch.tensor(v,device=self.dev) for k,v in self.basepred.items()}
            refs=np.concatenate([self.data[k]['p'] for k in ORIG])
            phasors=np.exp(1j*refs.astype('f8'))
            self.constant=np.angle(phasors.mean())
            self.meanmap=np.angle(phasors.mean(0))
            for name,val in (('constant',self.constant),('mean_map',self.meanmap),('smooth2',None)):
                q={k:np.broadcast_to(val,p.shape) if val is not None else met.smooth(p,2) for k,p in self.basepred.items()}
                self.controls[name]=self.measure(q)

    def predict(self,full=False):
        pred={}
        with torch.inference_mode():
            for k,d in self.data.items():
                vals=[]
                for i in range(0,len(d['p']),32):
                    if full:
                        amp,p=self.model(torch.tensor(d['x'][i:i+32],device=self.dev))
                        if np.max(np.abs(amp.cpu().numpy()-d['amp'][i:i+32]))>5e-5:
                            raise ValueError('Changed amplitude')
                    else:
                        p=self.model.decoder2(d['h'][i:i+32])*math.pi
                    vals.append(p.cpu().numpy())
                pred[k]=np.concatenate(vals)
        return pred

    def measure(self,pred,detailed=False):
        vals={}
        for k,q in pred.items():
            d=self.data[k];p=d['p']
            m=phase_stats(q,p)
            if d['roi'] is not None:
                m.update(structure.score(q,p,d['roi']))
                if self.rank:
                    ph=np.exp(1j*q[:,0].astype('f8'))
                    obs=d['x'][:,0]/self.ident['multiplier']
                    for name,amp in [('predicted_amp',d['amp']),('reference_amp',d['a'])]:
                        sim=optics.intensity(amp[:,0]*self.scale*ph,self.probe)
                        tv,h,_=optics.residual(obs,sim)
                        m[name+'_TV']=float(tv.mean());m[name+'_Hellinger']=float(h.mean())
            if detailed:
                m.update(met.raw_metrics(d['amp'],q,d['a'],p,self.scale))
                ref=met.Reference(p)
                m.update(ref.score(q)[0])
                seeds=read(ROOT/'configs/journal_agent_v9/tasks.json')['mismatch_seeds']
                perms=met.permutations(d['boxes'],seeds)
                m.update(met.paired_metrics(q,ref,perms,m['E1']))
                if d['roi'] is not None:
                    er=[structure.score(q[r['perm']],p,d['roi'])['E_profile'] for r in perms]
                    m['mismatch_profile']=er;m['pair_profile_gap']=float(np.mean(er)-m['E_profile'])
            vals[k]=m
        return vals

    def gate(self,vals):
        return rules(vals,self.zero,self.controls,self.rank)

    def reset(self):
        self.model.load_state_dict(self.state)
        self.model.requires_grad_(False)

    def variables(self,space):
        self.reset()
        if space=='u89':
            v=torch.nn.Parameter(torch.zeros(89,dtype=torch.float32,device=self.dev))
            return v,[v]
        if space!='phase':raise ValueError(space)
        self.model.decoder2.requires_grad_(True)
        return None,list(self.model.decoder2.parameters())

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

    def start(self):
        folder=OUT/'support'/self.base
        if (folder/'anchors.json').exists():return
        self.reset()
        exact=self.predict(full=True)
        maxerr=max(np.max(abs(q-self.basepred[k])) for k,q in exact.items())
        v,params=self.variables('u89')
        self.w.write_vector(v.detach().cpu().tolist())
        changes=self.w.audit_state()
        if changes['changed_elements'] or maxerr>5e-5:
            raise ValueError('Zero or cache consistency')
        # Check the new combined structure objective away from the anchor/cap kink.
        with torch.no_grad():v.fill_(.011)
        value=self.loss(v,1,True)
        g=torch.autograd.grad(value,v)[0]
        direction=g/g.norm().clamp_min(1e-12);delta=.003
        with torch.no_grad():
            fd=num((self.loss(v+delta*direction,1,True)-self.loss(v-delta*direction,1,True))/(2*delta))
        slope=num(g@direction)
        if not abs(fd-slope)<max(.002,.15*abs(slope)) or slope<=0:
            raise ValueError(f'Structure gradient direction {fd}, {slope}')
        for k in ORIG:
            d=self.data[k]
            npz(folder/(k+'_roi.npz'),ids=d['ids'],boxes=d['boxes'],**d['roi'])
        npz(folder/'constant_map.npz',constant=self.constant,mean_map=self.meanmap)
        self.reset()
        save(folder/'anchors.json',dict(zero=self.zero,controls=self.controls,cache=self.cache_id,inputs=sum(len(d['p']) for d in self.data.values()),
             zero_audit=changes,cached_vs_complete_max_rad=float(maxerr),gradient=dict(finite_difference=fd,autograd=slope,epsilon=delta),
             environment=dict(python=sys.executable,version=sys.version.split()[0],torch=torch.__version__,device='mps',dtype='float32',platform=platform.platform()),
             engineering=dict(full_model_inputs=sum(len(d['p']) for d in self.data.values()),gradient_batch_inputs=48,finite_difference_forward_inputs=96)))


def snapshot(ex,space,v):
    return v.detach().cpu().clone() if space=='u89' else {k:t.detach().cpu().clone() for k,t in ex.model.decoder2.state_dict().items()}


def restore(ex,space,saved):
    if space=='u89':ex.w.write_vector(saved.tolist())
    else:ex.model.decoder2.load_state_dict(saved)


def prefix(ex,folder,space,lr,step,v):
    ck=folder/f'candidate_{step:03d}.pth';val=snapshot(ex,space,v)
    dump_state(ck,val)
    if space=='u89':ex.w.write_vector(val.tolist())
    scores=ex.measure(ex.predict())
    return dict(step=step,space=space,lr=lr,base=ex.base,metrics=scores,gate=ex.gate(scores),
        checkpoint=str(ck.relative_to(OUT)),sha256=sha(ck),full_support_frames=sum(len(d['p']) for d in ex.data.values()))


def train(ex,space,lr):
    folder=OUT/'recovery'/space/ex.base/str(lr)
    done=folder/'complete.json'
    if done.exists():return read(done)
    v,params=ex.variables(space)
    opt=torch.optim.Adam(params,lr=lr,betas=(.9,.999),eps=1e-8,weight_decay=0)
    resumed=folder/'resume.pth'
    state=torch.load(resumed,weights_only=True,map_location='cpu') if resumed.exists() else None
    if state:
        if v is not None:
            with torch.no_grad():v.copy_(state['current'])
        else:restore(ex,space,state['current'])
        opt.load_state_dict(state['optimizer'])
    step0=state['step'] if state else 0
    secs=state['seconds'] if state else 0.
    start=time.perf_counter()
    if not (folder/'step_000.json').exists():
        save(folder/'step_000.json',prefix(ex,folder,space,lr,0,v))
    for step in range(step0+1,121):
        loss=ex.loss(v,step)
        opt.zero_grad(set_to_none=True);loss.backward()
        norm=torch.linalg.vector_norm(torch.stack([p.grad.norm() for p in params]))
        if not math.isfinite(num(loss)) or not math.isfinite(num(norm)):
            raise ArithmeticError(f'Nonfinite gradient {ex.base} {space} {lr} {step}')
        opt.step()
        if v is not None:
            with torch.no_grad():v.clamp_(-1,1)
        if step%5==0:
            record=prefix(ex,folder,space,lr,step,v)
            record.update(update_loss=num(loss),grad_norm=num(norm))
            save(folder/f'step_{step:03d}.json',record)
            # Atomic checkpoint commits a complete prefix, including optimizer moments.
            dump_state(resumed,dict(step=step,current=snapshot(ex,space,v),optimizer=opt.state_dict(),seconds=secs+time.perf_counter()-start))
    elapsed=secs+time.perf_counter()-start
    out=dict(base=ex.base,space=space,lr=lr,updates=120,parameters=sum(p.numel() for p in params),
        backward_inputs=120*48,update_forward_inputs=120*48,full_score_forward_inputs=25*sum(len(d['p']) for d in ex.data.values()),
        candidates=25,seconds=elapsed)
    save(done,out)
    print(f"{ex.base} {space} lr={lr:g}: 120 updates, {elapsed:.1f} s",flush=True)
    return out


def calibrate(ex):
    folder=OUT/'support'/ex.base
    if (folder/'calibrator.json').exists():return
    start=time.perf_counter();rows=[]
    for i,gain in enumerate((-1,-.5,0,.5,1)):
        for j,bias in enumerate((-1,-.5,0,.5,1)):
            u=np.zeros(89,np.float32);u[72:88]=gain;u[88]=bias
            ex.w.write_vector(u);s=ex.measure(ex.predict())
            rows.append(dict(index=i*5+j,gain=1+.5*gain,pre_tanh_bias_delta=.1*bias,u=u.tolist(),metrics=s,gate=ex.gate(s)))
    ex.reset()
    save(folder/'calibrator.json',dict(candidates=rows,seconds=time.perf_counter()-start,phase_forward_inputs=25*sum(len(d['p']) for d in ex.data.values())))


def records(space,base):
    paths=sorted((OUT/'recovery'/space/base).glob('*/step_*.json'))
    return [read(p) for p in paths]


def pick(rows,strict=True):
    pool=[r for r in rows if not strict or r['gate']['passes']]
    return min(pool,key=lambda r:(r['gate']['mean_profile'],r.get('step',r.get('index',0)),r.get('lr',0))) if pool else None


def numerical():
    cfg=locked()
    if not read(OUT/'positive/summary.json')['passed']:raise ValueError('Positive-control stage failed')
    if (OUT/'recovery/decision.json').exists():return read(OUT/'recovery/decision.json')
    numerical_lock=OUT/'recovery/numerical_lock.json'
    codepath=Path(__file__)
    if numerical_lock.exists():
        if read(numerical_lock)['numerical_sha256']!=sha(codepath):raise ValueError('Numerical source changed after lock')
    else:save(numerical_lock,dict(stamp=time.time(),config=sha(CFG),numerical_sha256=sha(codepath),matrix=cfg['matrix'],gate=cfg['recoverability']['gate']))
    reports={};failures=[]
    for space,rates in cfg['recoverability']['spaces'].items():
        reports[space]={}
        for b in BASES:
            ex=OpticalRun(b);ex.start();calibrate(ex)
            for lr in rates:
                folder=OUT/'recovery'/space/b/str(lr);failure=folder/'failure.json'
                if failure.exists():
                    failures.append(read(failure));continue
                try:train(ex,space,lr)
                except (ArithmeticError,FloatingPointError) as e:
                    rec=dict(base=b,lr=lr,space=space,reason=repr(e),last_committed=max([p.stem for p in folder.glob('step_*.json')],default=None))
                    save(failure,rec);failures.append(rec);ex.reset()
            rows=records(space,b);win=pick(rows);best=pick(rows,False)
            reports[space][b]=dict(prefixes=len(rows),strict_pass=sum(r['gate']['passes'] for r in rows),
                caps_pass=sum(r['gate']['caps_pass'] for r in rows),winner=win,diagnostic_best=best)
        ready=[b for b in BASES if reports[space][b]['winner']]
        if ready:break
    result=dict(space=space if ready else None,bases=ready,results=reports,failures=failures,
                decision='run_locked_main' if ready else 'no_recoverability_in_registered_spaces',timestamp=time.time())
    save(OUT/'recovery/decision.json',result);return result
