"""Selection seal, separate-process reload, unified retrospective evaluation and read-only audit."""
import os
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from .common import ROOT,OUT,CFG,OLD,BASES,ORIG,DOM,read,save,sha,ah,locked,npz,table
from .experiment import OpticalRun,pick,restore,records,dump_state
from . import structure
from .. import attribution_metrics_v8 as met,fullphase_v5 as v5


def status():
    p=OUT/'recovery/decision.json'
    stages=['protocol.json','optics/closure.json','positive/summary.json','recovery/decision.json','main/complete.json',
            'selection_seal.json','reload_seal.json','evaluation/complete.json','acceptance.json']
    return dict(study='journal_optical_v10',stages={s:(OUT/s).is_file() for s in stages},
        completed_trajectories=len(list((OUT/'recovery').glob('*/*/*/complete.json'))),
        committed_prefixes=len(list((OUT/'recovery').glob('*/*/*/step_*.json'))),
        normal_llm=len({p.parents[1] for p in (OUT/'main').glob('**/dispatch.json')}),
        decision=read(p)['decision'] if p.exists() else None)


def mainstage():
    dest=OUT/'main/complete.json'
    if dest.exists():return read(dest)
    dec=read(OUT/'recovery/decision.json')
    if dec['bases']:
        from .controller import run_matrix
        from .resume import reconcile
        reconcile()
        return run_matrix(dec)
    out=dict(scientific_stop=True,reason=dec['decision'],active_bases=[],normal_requests=0,transport_dispatches=0,
             backprop_steps=0,rules_run=0,trials=[],decided=time.time(),scope=read(CFG)['matrix'])
    save(dest,out)
    return out


def state_hash(state):
    import hashlib
    h=hashlib.sha256()
    for name,t in sorted(state.items()):
        h.update(name.encode());h.update(bytes.fromhex(ah(t.detach().cpu().numpy())))
    return h.hexdigest()


def seal():
    dest=OUT/'selection_seal.json'
    if dest.exists():return read(dest)
    main=read(OUT/'main/complete.json')
    dec=read(OUT/'recovery/decision.json')
    rows=[];sources={}
    start=time.perf_counter()
    for b in BASES:
        ex=OpticalRun(b)
        def freeze(name,role,expected,provenance,space=None,checkpoint=None,u=None,post='model'):
            ex.reset()
            if checkpoint:
                if sha(OUT/checkpoint)!=provenance['sha256']:raise ValueError(checkpoint)
                restore(ex,space,v5.load_state(OUT/checkpoint))
            if u is not None:ex.w.write_vector(u)
            state={k:t.detach().cpu() for k,t in ex.model.state_dict().items()}
            uid=state_hash(state)
            if not all(torch.equal(t,ex.state[k]) for k,t in state.items() if not k.startswith('decoder2.')):
                raise ValueError('Non-target weights changed')
            ck=OUT/'selected/states'/(uid+'.pth')
            if not ck.exists():dump_state(ck,state)
            sources[uid]=dict(path=str(ck.relative_to(OUT)),sha256=sha(ck))
            rid=b+'/'+name
            rec=dict(id=rid,base=b,name=name,role=role,post=post,uid=uid,checkpoint_sha256=sources[uid]['sha256'],
                origin=provenance,support=expected,phase_parameters_changed=sum(int((state[k]!=ex.state[k]).sum()) for k in state if k.startswith('decoder2.')))
            rows.append(rec)
        freeze('zero','frozen_base',ex.zero,{'base_sha256':ex.ident['sha256']})
        for tag in ('constant','mean_map','smooth2'):
            freeze(tag,'degradation_control',ex.controls[tag],{'fit_domain':'F1+F2 original','sigma_px':2 if tag=='smooth2' else None},post=tag)
        cal=read(OUT/'support'/b/'calibrator.json')['candidates']
        best=pick(cal)
        if best:
            freeze('calib2','registered_selection',best['metrics'],{'index':best['index'],'gain':best['gain'],'bias_delta':best['pre_tanh_bias_delta']},u=best['u'])
        else:freeze('calib2','registered_zero_fallback',ex.zero,{'fallback':'zero','grid_points':25})
        diagnostic=pick(cal,False)
        freeze('calib2_diagnostic','minimum_support_profile_without_gate',diagnostic['metrics'],
            {'index':diagnostic['index'],'gain':diagnostic['gain'],'bias_delta':diagnostic['pre_tanh_bias_delta']},u=diagnostic['u'])
        for space,cells in dec['results'].items():
            d=cells[b]
            for tag,r in [('registered',d['winner']),('diagnostic',d['diagnostic_best'])]:
                if r is None:
                    freeze(space+'_'+tag,'registered_zero_fallback',ex.zero,{'fallback':'zero','space':space})
                else:
                    freeze(space+'_'+tag,'registered_selection' if tag=='registered' else 'minimum_support_profile_without_gate',
                        r['metrics'],{'step':r['step'],'lr':r['lr'],'sha256':r['sha256'],'gate':r['gate'],'candidate':r['checkpoint']},
                        space=space,checkpoint=r['checkpoint'])
        for trial in main['trials']:
            if trial['base']!=b:continue
            winner=trial['winner']
            if winner:
                freeze(trial['id'],'registered_main',winner['metrics'],winner,space=dec['space'],checkpoint=winner['checkpoint'])
            else:freeze(trial['id'],'registered_main_zero_fallback',ex.zero,{'fallback':'zero'})
    inference=dict(dataset='ALS COSMIC LFP',phase='native rad',amplitude='sigmoid output times historical TP2 amplitude scale',
        input_multiplier=read(OUT/'protocol.json')['bases'][BASES[0]]['multiplier'],case_indices=read(CFG)['case_indices'],
        model='src.model.PtychoNN',device='mps',dtype='float32',edits='decoder2 only',post_rules=read(CFG)['recoverability']['controls'])
    save(OUT/'selected/inference.json',inference)
    manifest=dict(pid=os.getpid(),completed=time.time(),seconds=time.perf_counter()-start,rows=rows,states=sources,
        decision_sha256=sha(OUT/'recovery/decision.json'),main_sha256=sha(OUT/'main/complete.json'),config_sha256=sha(CFG))
    save(dest,manifest);return manifest


def postprocess(pred,tag,means):
    if tag=='model':return pred
    if tag=='smooth2':return {k:met.smooth(v,2) for k,v in pred.items()}
    return {k:np.broadcast_to(means[tag],v.shape) for k,v in pred.items()}


def key_for(r):
    return r['uid']+'_'+r['post']


def evaluation(query):
    sealed=read(OUT/'selection_seal.json')
    role='evaluation' if query else 'reload'
    done=OUT/('evaluation/complete.json' if query else 'reload_seal.json')
    if done.exists():return read(done)
    if not query and os.getpid()==sealed['pid']:raise RuntimeError('Fresh process required')
    if query and not (OUT/'reload_seal.json').exists():raise PermissionError('Reload seal missing')
    start=time.perf_counter();identities={}
    for b in BASES:
        subsets=('T_original','H_new_original') if query else DOM
        ex=OpticalRun(b,subsets,released=query)
        with np.load(OUT/'support'/b/'constant_map.npz') as f:means={k:f[k] for k in f.files}
        bp=OUT/role/b
        if not (bp/'cache_identities.json').exists():save(bp/'cache_identities.json',ex.cache_id)
        if query and not (OUT/role/'reference_diffraction.json').exists():
            from . import optics
            tar=ex.data['T_original']
            original=tar['x'][:,0]/ex.ident['multiplier']
            obj=tar['a'][:,0]*ex.scale*np.exp(1j*tar['p'][:,0].astype('f8'))
            sim=optics.intensity(obj,ex.probe)
            tv,h,_=optics.residual(original,sim)
            flat=optics.residual(original,np.broadcast_to(optics.intensity(np.ones_like(ex.probe),ex.probe),original.shape))[0]
            ids=read(CFG)['case_indices']
            npz(OUT/role/'reference_diffraction.npz',ids=tar['ids'],TV=tv,Hellinger=h,flat_TV=flat,
                case_ids=tar['ids'][ids],measured_cases=original[ids],reference_cases=sim[ids])
            save(OUT/role/'reference_diffraction.json',dict(frames=len(tv),mean_TV=float(tv.mean()),mean_Hellinger=float(h.mean()),flat_mean_TV=float(flat.mean())))
        for uid,source in sealed['states'].items():
            rows=[r for r in sealed['rows'] if r['base']==b and r['uid']==uid]
            if not rows:continue
            pending=any(not (bp/(key_for(r)+'.json')).exists() for r in rows)
            if not pending:continue
            ck=OUT/source['path']
            if sha(ck)!=source['sha256']:raise ValueError('Selected checkpoint modified')
            state=v5.load_state(ck)
            if state_hash(state)!=uid:raise ValueError('Loaded state mismatch')
            ex.model.load_state_dict(state)
            if not all(torch.equal(ex.state[k],v) for k,v in state.items() if not k.startswith('decoder2.')):
                raise ValueError('Non-target changed on reload')
            forward_start=time.perf_counter()
            pred=ex.predict(full=True)
            full_seconds=time.perf_counter()-forward_start
            for post in dict.fromkeys(r['post'] for r in rows):
                sub=[r for r in rows if r['post']==post]
                name=key_for(sub[0]);path=bp/(name+'.json')
                if path.exists():continue
                val=postprocess(pred,post,means)
                metrics=ex.measure(val,detailed=True)
                delta=0.
                if not query:
                    for r in sub:
                        for k in subsets:
                            for field in ('J','MAE','E_profile','E_contrast','predicted_amp_TV','reference_amp_TV'):
                                if field in r['support'][k]:
                                    delta=max(delta,abs(metrics[k][field]-r['support'][k][field]))
                    if delta>2e-5:raise ValueError(f'Support reload drift {b} {name} {delta}')
                if query:
                    ids=read(CFG)['case_indices']
                    exdata=ex.data['T_original']
                    npz(bp/(name+'_cases.npz'),ids=exdata['ids'][ids],prediction=val['T_original'][ids,0],
                        reference=exdata['p'][ids,0],amplitude_pred=exdata['amp'][ids,0]*ex.scale,
                        amplitude_ref=exdata['a'][ids,0]*ex.scale,lines=exdata['roi']['lines'][ids],valid=exdata['roi']['valid'][ids])
                    if not (bp/'query_roi.npz').exists():
                        npz(bp/'query_roi.npz',ids=exdata['ids'],boxes=exdata['boxes'],**exdata['roi'])
                save(path,dict(base=b,uid=uid,post=post,methods=[r['name'] for r in sub],metrics=metrics,
                    max_support_delta=delta if not query else None,cache_probe='full encoder + both decoders; amplitude equality checked against immutable cache',
                    full_forward_seconds_shared_by_uid=full_seconds,full_forward_inputs_shared_by_uid=sum(len(ex.data[k]['p']) for k in subsets),
                    ids_sha256={k:ah(ex.data[k]['ids']) for k in subsets},pid=os.getpid()))
        for r in sealed['rows']:
            if r['base']==b:
                path=bp/(key_for(r)+'.json')
                identities[r['id']]=dict(result=str(path.relative_to(OUT)),sha256=sha(path))
    marker=dict(completed=time.time(),pid=os.getpid(),results=identities,seconds=time.perf_counter()-start,
        selection_sha256=sha(OUT/'selection_seal.json'),prerequisite_sha256=sha(OUT/'reload_seal.json') if query else None)
    save(done,marker);return marker


def verify():
    cfg=locked();pr=read(OUT/'protocol.json')
    protected={**pr['history_sha256'],**read(OUT/'historical_context.json')['source_sha256']}
    for key,val in protected.items():
        if sha(ROOT/key)!=val:raise ValueError('Changed historical input '+key)
    d=read(OUT/'recovery/decision.json')
    numlock=read(OUT/'recovery/numerical_lock.json')
    if sha(Path(__file__).with_name('experiment.py'))!=numlock['numerical_sha256']:raise ValueError('Numerical source changed')
    count=0;steps=0;costf=0;costb=0
    for space,cells in d['results'].items():
        for b,cell in cells.items():
            rows=records(space,b)
            for r in rows:
                if sha(OUT/r['checkpoint'])!=r['sha256']:raise ValueError('Candidate mismatch')
            replay=pick(rows)
            if (replay and replay['sha256'])!=(cell['winner'] and cell['winner']['sha256']):raise ValueError('Selection replay')
            anc=read(OUT/'support'/b/'anchors.json')
            from .experiment import rules
            if any(r['gate']!=rules(r['metrics'],anc['zero'],anc['controls'],read(OUT/'optics/closure.json')['usable_for_ranking']) for r in rows):
                raise ValueError('Full-support gate mismatch')
            for lr in cfg['recoverability']['spaces'][space]:
                p=OUT/'recovery'/space/b/str(lr)/'complete.json'
                if p.exists():
                    rec=read(p)
                    if sorted(r['step'] for r in rows if r['lr']==lr)!=list(range(0,121,5)):raise ValueError('Lost prefix')
                    steps+=rec['updates'];costf+=rec['full_score_forward_inputs']+rec['update_forward_inputs'];costb+=rec['backward_inputs']
            count+=len(rows)
    frozen_cache_files=0
    for b in BASES:
        for phase in ('reload','evaluation'):
            for dom,manifest in read(OUT/phase/b/'cache_identities.json').items():
                basecache=OLD/'engine_cache/C05'/b/dom
                if read(basecache/'cache.json')['key']!=manifest['key']:raise ValueError('Frozen encoding header changed')
                for item,digest in manifest['files'].items():
                    if sha(basecache/(item+'.npy'))!=digest:raise ValueError('Frozen encoding array changed')
                    frozen_cache_files+=1
    s=read(OUT/'selection_seal.json')
    for rec in s['states'].values():
        if sha(OUT/rec['path'])!=rec['sha256']:raise ValueError('Selected full state changed')
    reload=read(OUT/'reload_seal.json');q=read(OUT/'evaluation/complete.json')
    if not (s['completed']<=reload['completed']<=q['completed'] and reload['pid']!=s['pid'] and q['prerequisite_sha256']==sha(OUT/'reload_seal.json')):
        raise ValueError('Evaluation order')
    for rec in [reload,q]:
        if set(rec['results'])!={r['id'] for r in s['rows']}:raise ValueError('Missing result')
        if any(sha(OUT/i['result'])!=i['sha256'] for i in rec['results'].values()):raise ValueError('Metric digest')
    requests=list((OUT/'main').glob('**/dispatch.json'))
    if (not d['bases'] and requests) or len(requests)>576:raise ValueError('Dispatch gate')
    from .audit import provider_audit
    online=provider_audit(read(OUT/'main/complete.json'))
    return dict(passed=True,provider=online,protected_history=len(protected),checked_frozen_cache_arrays=frozen_cache_files,replayed_prefixes=count,recovery_updates=steps,
        recovery_forward_inputs=costf,recovery_backward_inputs=costb,normal_or_retry_dispatches=len(requests),
        selected_distinct_states=len(s['states']),selected_method_records=len(s['rows']),max_support_delta=max(read(OUT/r['result'])['max_support_delta'] for r in reload['results'].values()),
        fresh_process_verified=True,query_preceded_by_support_reload=True)


def dispatch(arg):
    if arg=='status':return status()
    if arg=='verify':return verify()
    if arg=='main':
        v=mainstage();return {k:v.get(k) for k in ('scientific_stop','normal_requests','reason')}
    if arg=='seal':return {'selected_rows':len(seal()['rows'])}
    if arg=='reload':return {'reloaded_rows':len(evaluation(False)['results'])}
    if arg=='query':return {'evaluated_rows':len(evaluation(True)['results'])}
    if arg=='report':
        from .report import build
        return build()
    if arg=='resume':
        for stage in ('optics','recovery','main','seal','reload','query','report'):
            if stage=='report' and (OUT/'acceptance.json').exists():continue
            try:
                subprocess.run([sys.executable,'-B',str(ROOT/'scripts/journal_optical_v10.py'),stage],cwd=ROOT,check=True)
            except subprocess.CalledProcessError:
                if stage=='main' and (OUT/'main/blocked_resumable.json').exists():
                    from .report import partial
                    return partial()
                raise
        return verify()
    raise ValueError(arg)
