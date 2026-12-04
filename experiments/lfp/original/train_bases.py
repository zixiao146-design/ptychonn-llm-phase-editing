"""TP2 train/dev only. A shared initial tensor state and epoch order for each paired run."""
import math
import os
import time
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from . import diagnosis_v7a as d
from .common import environment, seed_all, synchronize, write_json, sha256
from .engine import atomic_torch_save, cpu_state_dict, training_epoch, evaluate
from .journal_base_v7 import data_arrays, predict, score, LOSS_CFG, MAE, L2, J
from .journal_data_v7 import read, arr
from .metrics import losses
from .model import PtychoNN

BASE=d.OUT/'bases'
OLD=d.OLD/'bases'
CFG=read(d.OLD.parent.parent/'configs/journal_feasibility_v7.json')['base']
STAGES=['encoder.1','encoder.4','encoder.9','encoder.14','decoder1.9','decoder1.14','decoder1.16',
        'decoder2.4','decoder2.9','decoder2.13','decoder2.15','decoder2.16']

def source(which, target=1):
    return data_arrays(d.path_ids('TP2',which),target,d.MAN)

def audit():
    if (BASE/'source_audit.json').exists():return
    t=time.perf_counter();device=d.select_device('mps')
    ids=d.path_ids('TP2','train')[:8]
    x,a,p=data_arrays(ids,1,d.MAN)
    raw=arr('TP2','diff3d')[ids].reshape(x.shape)
    lab=arr('TP2','label')[ids].reshape(x.shape)
    assert np.array_equal(x,raw*np.float32(d.FACTOR)) and np.array_equal(a,np.abs(lab)/d.SCALE) and np.array_equal(p,np.angle(lab))
    inputs=[torch.from_numpy(t).to(device) for t in (x,a,p)]
    records=[];activations=[];weights=[];counts={}
    for b in ('B1','B2'):
        folder=OLD/b
        initial=d.state(folder/'initial.pth');snap=d.state(folder/'resume.pth')
        meta=read(folder/'training.json')
        counts[b]=dict(steps=sorted(set(int(s['step']) for s in snap['optimizer']['state'].values())),
                     expected=meta['updates'],epochs=meta['epochs'],best_epoch=meta['best_epoch'],
                     first_last_lr=[snap['history'][i]['lr'] for i in (0,-1)],schedule=snap['scheduler']['last_epoch'])
        for stage,st in [('initial',initial),('best',d.state(folder/'best_state_dict.pth')),('last',snap['model'])]:
            model=d.model_from(st,device)
            hooks=[]
            def observe(name):
                def hook(_,args,y):
                    v=y.detach().cpu().numpy()
                    activations.append(dict(base=b,stage=stage,layer=name,sd_across_frames=float(v.std(axis=0).mean()),
                        rms=float(np.sqrt(np.square(v,dtype='f8').mean())),zero_fraction=float((v==0).mean()),
                        min=float(v.min()),max=float(v.max())))
                return hook
            for name in STAGES:
                hooks.append(model.get_submodule(name).register_forward_hook(observe(name)))
            pa,pp=model(inputs[0])
            loss,_,_=losses(pa,pp,inputs[1],inputs[2],LOSS_CFG)
            loss.backward()
            for h in hooks:h.remove()
            pa=pa.detach().cpu().numpy();pp=pp.detach().cpu().numpy()
            proper,_=score(pa,pp,a,p,d.SCALE);wrong,_=score(np.roll(pa,1,0),np.roll(pp,1,0),a,p,d.SCALE)
            records.append(dict(base=b,stage=stage,paired=proper[MAE],shuffled=wrong[MAE],
                                phase_pixel_sd=float(pp.std(0).mean()),amp_pixel_sd=float(pa.std(0).mean())))
            for block in ('encoder','decoder1','decoder2'):
                params=[(n,q) for n,q in model.named_parameters() if n.startswith(block+'.')]
                grad=math.sqrt(sum(float(q.grad.detach().cpu().double().square().sum()) for _,q in params if q.grad is not None))
                change=math.sqrt(sum(float((st[n]-initial[n]).double().square().sum()) for n,_ in params))
                nzero=sum(int(torch.count_nonzero(q.grad.detach().cpu())) for _,q in params if q.grad is not None)
                weights.append(dict(base=b,stage=stage,block=block,grad_l2=grad,nonzero_gradient_entries=nzero,
                                    none_grad_parameters=sum(q.grad is None for _,q in params),change_l2_from_initial=change))
    d.table('bases/old_activations',activations);d.table('bases/old_updates',weights)
    write_json(BASE/'source_audit.json',dict(ids=ids,input_rms=float(np.sqrt(np.square(x,dtype='f8').mean())),
              pair_scale_assertions=True,checkpoints=['exact historical initial','best','last stored resume'],
              snapshots=records,counts=counts,environment=environment(device)))
    d.stage_cost('old_source_audit',t,forward_inputs=48,backward_inputs=48,optimizer_steps=0)
    print(records,counts)

def schemes():
    dec=read(BASE/'decision.json')
    assert dec['audit_sha256']==sha256(BASE/'source_audit.json')
    return dec['schemes']

def train_member(scheme,seed,cfg,device,initpath,trainset,devloader):
    folder=BASE/f'{scheme}_{seed}';folder.mkdir(parents=True,exist_ok=True)
    decision=sha256(BASE/'decision.json')
    if (folder/'training.json').exists():
        assert read(folder/'training.json')['decision_sha256']==decision
        return
    seed_all(seed)
    model=d.model_from(d.state(initpath),device)
    opt=torch.optim.Adam(model.parameters(),lr=cfg['lr'])
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=30,eta_min=.0001)
    resume=folder/'resume.pth'
    hist=[];best=math.inf;best_epoch=bad=0
    if resume.exists():
        snap=d.state(resume);assert snap['decision']==decision
        model.load_state_dict(snap['model']);opt.load_state_dict(snap['optimizer']);sched.load_state_dict(snap['scheduler'])
        hist,best,best_epoch,bad=[snap[k] for k in ('history','best','best_epoch','bad')]
        # Immutable epoch snapshots provide the matching best state even across interrupted ledger writes.
    for epoch in range(len(hist)+1,CFG['epochs']+1):
        if bad>=CFG['patience']:break
        marker=folder/f'epoch_{epoch:02d}.started.json'
        if marker.exists():raise RuntimeError(f'Uncommitted epoch requires inspection: {marker}')
        write_json(marker,dict(pid=os.getpid(),unix=time.time(),order_seed=720000+epoch))
        loader=DataLoader(trainset,batch_size=32,shuffle=True,num_workers=0,generator=torch.Generator().manual_seed(720000+epoch))
        tick=time.perf_counter();lr=opt.param_groups[0]['lr']
        tr=training_epoch(model,loader,device,opt,LOSS_CFG)
        dv=evaluate(model,devloader,device,d.SCALE)
        if dv[MAE]<best-CFG['min_delta']:
            best=dv[MAE];best_epoch=epoch;bad=0
            atomic_torch_save(cpu_state_dict(model),folder/'best_state_dict.pth')
        else:bad+=1
        synchronize(device)
        hist.append(dict(epoch=epoch,lr=lr,train=tr,dev=dv,seconds=time.perf_counter()-tick,order_seed=720000+epoch))
        sched.step()
        atomic_torch_save(dict(model=cpu_state_dict(model),optimizer=opt.state_dict(),scheduler=sched.state_dict(),
            history=hist,best=best,best_epoch=best_epoch,bad=bad,decision=decision),resume)
        write_json(folder/'epochs.json',hist)
        print(scheme,seed,epoch,round(dv[MAE],6),flush=True)
    counts={int(s['step']) for s in opt.state.values()}; assert counts=={128*len(hist)}
    write_json(folder/'training.json',dict(seed=seed,scheme=scheme,source='TP2',initial_path=str(initpath.relative_to(d.OUT)),
        initial_sha256=sha256(initpath),checkpoint_sha256=sha256(folder/'best_state_dict.pth'),best_epoch=best_epoch,
        best_metrics=hist[best_epoch-1]['dev'],epochs=len(hist),updates=128*len(hist),train_presentations=4096*len(hist),
        dev_presentations=512*len(hist),epoch_seconds=sum(r['seconds'] for r in hist),recipe=cfg,shared_config=CFG,
        decision_sha256=decision,structure=model.verify_structure(),environment=environment(device),pid=os.getpid()))

def panel():
    if (BASE/'panel_trained.json').exists():return
    t=time.perf_counter(); cfgs=schemes(); device=d.select_device('mps')
    for seed in d.SPEC['source_panel']['seeds']:
        initpath=BASE/f'initial_{seed}.pth'
        if not initpath.exists():
            seed_all(seed);atomic_torch_save(cpu_state_dict(PtychoNN()),initpath)
        for name,cfg in cfgs.items():
            folder=BASE/f'{name}_{seed}'
            if (folder/'failure.json').exists():continue
            xx=source('train',cfg['input_rms_target']);dv=source('dev',cfg['input_rms_target'])
            trainset=TensorDataset(*map(torch.from_numpy,xx))
            devloader=DataLoader(TensorDataset(*map(torch.from_numpy,dv)),batch_size=32,num_workers=0)
            try:
                train_member(name,seed,cfg,device,initpath,trainset,devloader)
            except FloatingPointError as e:
                write_json(folder/'failure.json',dict(reason=repr(e),pid=os.getpid(),unix=time.time()))
    write_json(BASE/'panel_trained.json',dict(unix=time.time(),decision=sha256(BASE/'decision.json')))
    d.stage_cost('panel',t)

def reload_panel():
    if (BASE/'panel_reloaded.json').exists():return
    assert (BASE/'panel_trained.json').exists()
    t=time.perf_counter();dev=d.select_device('mps')
    _,ta,tp=source('train')
    am=ta.mean(axis=0,dtype='f8').astype('f4')
    pm=np.arctan2(np.sin(tp).mean(0,dtype='f8'),np.cos(tp).mean(0,dtype='f8')).astype('f4')
    rows=[];count=0
    for seed in d.SPEC['source_panel']['seeds']:
        for name,cfg in schemes().items():
            folder=BASE/f'{name}_{seed}'
            if (folder/'failure.json').exists():
                rows.append(dict(seed=seed,scheme=name,numeric_gate=False,failure=str(read(folder/'failure.json'))))
                continue
            m=read(folder/'training.json');ck=folder/'best_state_dict.pth'
            assert m['checkpoint_sha256']==sha256(ck) and m['pid']!=os.getpid()
            if not (folder/'reload.json').exists():
                x,a,p=source('dev',cfg['input_rms_target'])
                pa,pp=predict(d.model_from(d.state(ck),dev),x,dev);count+=len(x)
                vals=[score(va,vp,a,p,d.SCALE)[0] for va,vp in [(pa,pp),(np.roll(pa,1,0),np.roll(pp,1,0)),(am,pm)]]
                delta=max(abs(vals[0][k]-m['best_metrics'][k]) for k in d.MEAS.values())
                assert delta<=1e-6,delta
                gate=all(vals[0][k]<min(v[k] for v in vals[1:]) for k in (MAE,L2))
                ix=np.array([0,len(x)//3,2*len(x)//3])
                d.np_save(folder/'fixed.npz',ids=np.array(d.path_ids('TP2','dev'))[ix],phase=p[ix],prediction=pp[ix],amplitude=pa[ix])
                write_json(folder/'reload.json',dict(checkpoint_sha256=sha256(ck),pid=os.getpid(),proper=vals[0],shuffled=vals[1],
                    independent=vals[2],mean_pixel_sd=float(pp.std(0).mean()),numeric_gate=bool(gate),max_abs=delta))
            r=read(folder/'reload.json')
            rows.append(dict(seed=seed,scheme=name,epochs=m['epochs'],best_epoch=m['best_epoch'],updates=m['updates'],
                     seconds=m['epoch_seconds'],numeric_gate=r['numeric_gate'],mean_pixel_sd=r['mean_pixel_sd'],
                     reload_max_abs=r['max_abs'],**{f'{kind}_{k}':r[kind][v] for kind in ['proper','shuffled','independent'] for k,v in d.MEAS.items()},
                     initial_sha256=m['initial_sha256'],checkpoint_sha256=m['checkpoint_sha256']))
    d.table('base_panel',rows)
    write_json(BASE/'panel_reloaded.json',dict(pid=os.getpid(),unix=time.time()))
    d.stage_cost('panel_reload',t,forward_inputs=count)

def decide():
    dest=BASE/'decision.json'
    if dest.exists():return
    assert not list(BASE.glob('*/training.json'))
    a=read(BASE/'source_audit.json')
    write_json(dest,dict(unix=time.time(),audit_sha256=sha256(BASE/'source_audit.json'),code_sha256=sha256(__file__),
        reason='TP2 only. B1 bottleneck zero fraction rises from 44.69% to 98.97% at best and 99.99% at last; encoder gradient 1.74e-7 at last, vs 0.261 in B2. The first optimizer steps and initial LR were executed normally. Test whether less aggressive early updates reduce entry into the nearly silent state. This does not identify LR as the historical cause.',
        schemes={'C0_current':dict(input_rms_target=1,lr=.001),'C1_lower_lr':dict(input_rms_target=1,lr=.0003)},
        changed_fields=['Adam initial/peak lr; cosine intermediate rates follow from this single change, eta_min stays 0.0001'],
        unchanged='batch, data, order, initialization, architecture, objective, clip, stopping, scheduler family, terminal LR, metrics, fixed cases and gate match v7',
        seeds=d.SPEC['source_panel']['seeds'],seed_check='No prior use in v7 base protocol, training records, source/config/script history for this purpose.',
        additional_four_sample_updates=0,why='Both v7 four-position chains already beat shuffled and input-independent loss; full paired source validation directly tests collapse. Small-batch loss reduction is not the selection criterion.'))
