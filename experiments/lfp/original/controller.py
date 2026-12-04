"""One serial MPS executor with at most three concurrent stateless proposal requests."""
from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from .common import OUT,ROOT,OLD,CFG,DOM,ORIG,BASES,read,save,sha,locked
from .experiment import OpticalRun,dump_state,pick,snapshot,restore,num
from .. import fullphase_v5 as v5,attribution_metrics_v8 as met
from ..journal_agent_v9 import memory,transport

MAIN=OUT/'main'
PROMPT=ROOT/'configs/journal_optical_v10/controller_prompt.txt'
LATE={7,10,12,15}
EARLY={0,2,5}
OPT={'adam':torch.optim.Adam,'rms':torch.optim.RMSprop,'sgd':torch.optim.SGD}


def seen(prev,r):
    f=r['gate']
    def excess(src):
        caps=[v['excess']/v['limit'] for k,v in f['caps'].items() if k.startswith(('D_seen','H_seen'))==src]
        return max(caps)
    def fields(x,k):
        a=x[k]
        return {n:round(a[n],6) for n in ('J','MAE','E_profile','E_contrast','signed_contrast_ratio','predicted_amp_TV','reference_amp_TV','boundary_penalized_px')}
    return dict(regions={k:fields(r['metrics'],k) for k in ORIG},max_target_relative_excess=round(excess(False),6),
        max_source_relative_excess=round(excess(True),6),gates=f['regions'],all_caps=f['caps_pass'],eligible=f['passes'],
        mean_profile=round(f['mean_profile'],6),change_profile=round(f['mean_profile']-prev,6))


def edge_state(ex,pred,metrics,gate):
    scores={}
    for k in DOM[:4]:
        e,_=met.Reference(ex.data[k]['p']).score(pred[k])
        scores[k]={n:e[n] for n in ('E1','E4','energy_ratio1')}
    caps={k:{'relative_violation':max(0.,v['excess']/v['limit'])} for k,v in gate['caps'].items()}
    return dict(metrics=scores,feedback=dict(feasible=gate['caps_pass'],S=float(np.mean([m['E1'] for m in scores.values()])),
        violation=sum(v['relative_violation'] for v in caps.values()),caps=caps))


def brief(row):
    return dict(round=row['turn'],action=row['action'],profile=round(row['gate']['mean_profile'],6),caps=row['gate']['caps_pass'],
                eligible=row['gate']['passes'],probe=row.get('probe'))


class Track:
    def __init__(self,ex,method,rep,lr,lib):
        self.ex=ex;self.method=method;self.rep=rep;self.lr=lr;self.lib=lib
        self.base=ex.base;self.tag=method+(f'_{rep}' if rep else '')
        self.id=self.base+'/'+self.tag;self.folder=MAIN/'tracks'/self.id
        self.finished=self.folder/'complete.json'
        self.rows=[read(p) for p in sorted(self.folder.glob('turn_*.json'))]
        if not self.rows and not self.finished.exists():
            ex.reset()
            self.rows=[self.commit(0,{'op':'anchor'},0,None,0,None,None)]
        self.seen_id='trajectory-'+str(rep or 0)

    def commit(self,turn,action,updates,opt,seconds,probe,kind):
        ex=self.ex
        path=self.folder/f'candidate_{turn:02d}.pth'
        dump_state(path,snapshot(ex,'phase',None))
        optfile=self.folder/f'moments_{turn:02d}.pth'
        if opt is not None:dump_state(optfile,opt.state_dict())
        pred=ex.predict()
        scores=ex.measure(pred);gate=ex.gate(scores)
        row=dict(base=self.base,method=self.tag,turn=turn,step=updates,action=action,metrics=scores,gate=gate,
            checkpoint=str(path.relative_to(OUT)),sha256=sha(path),optimizer=kind,moments=str(optfile.relative_to(OUT)) if opt is not None else None,
            edge_state=edge_state(ex,pred,scores,gate),probe=probe,update_or_probe_seconds=seconds,
            cost=dict(update_forward_inputs=240 if action['op']=='update' else 0,backward_inputs=240 if action['op']=='update' else 0,
                probe_forward_inputs=48 if probe else 0,probe_backward_inputs=48 if probe else 0,
                complete_support_score_inputs=sum(len(d['p']) for d in ex.data.values())))
        save(self.folder/f'turn_{turn:02d}.json',row)
        return row

    def action_prompt(self):
        rows=self.rows;r=rows[-1];t=r['turn']+1
        previous=rows[-2] if len(rows)>1 else r
        cards=memory.retrieve(self.lib,self.method if self.method in ('M0','M2') else 'M0','C05',self.base,
            r['edge_state'],previous['edge_state']['feedback']['S'],r['turn']/24)
        cards=[json.loads(c) for c in cards]
        eligible=pick(rows)
        state=dict(trajectory=self.seen_id,base=self.base,decision=t,remaining_including_this=25-t,
            base_lr=self.lr,formal_updates=r['step'],current=seen(previous['gate']['mean_profile'],r),
            anchor=seen(rows[0]['gate']['mean_profile'],rows[0]),
            controls={k:{d:round(v[d]['E_profile'],6) for d in ORIG} for k,v in self.ex.controls.items()},
            best_eligible_turn=(eligible['turn'] if eligible else None),
            current_edge_auxiliary=r['edge_state']['metrics'],own_feedback=[brief(s) for s in rows[1:]],
            history_cards=cards,history_missing_fields=['E_profile','E_contrast','boundary','diffraction_TV'] if cards else [])
        text=PROMPT.read_text()+'\n'+json.dumps(state,sort_keys=True,separators=(',',':'),allow_nan=False)
        folder=self.folder/'calls'/f'{t:02d}'
        visible=dict(id=self.id+f'/{t:02d}',payload=state,text=text,cards=cards,
            utf8_bytes=len((transport.PREFIX+text).encode()),full_prompt_digest=__import__('hashlib').sha256((transport.PREFIX+text).encode()).hexdigest())
        file=folder/'visible.json'
        if file.exists() and read(file)!=visible:raise ValueError('Resumed visible packet differs')
        save(file,visible)
        return folder,text

    def rule(self):
        r=self.rows[-1]
        if not r['gate']['caps_pass']:
            return dict(op='update',optimizer='adam',group='late',factor=.5)
        return dict(op='update',optimizer='adam',group='all',factor=1)

    def advance(self,action):
        r=self.rows[-1];t=r['turn']+1;step=r['step'];ex=self.ex
        ex.reset()
        restore(ex,'phase',v5.load_state(OUT/r['checkpoint']))
        ex.model.decoder2.requires_grad_(True)
        pars=list(ex.model.decoder2.named_parameters())
        start=time.perf_counter()
        op=action['op'];kind=r['optimizer'];opt=None;probe=None
        if op=='rollback':
            best=pick(self.rows) or self.rows[0]
            restore(ex,'phase',v5.load_state(OUT/best['checkpoint']));kind=None
        if op=='update':kind=action['optimizer']
        if kind:
            opt=OPT[kind]([p for _,p in pars],lr=self.lr)
            if r['optimizer']==kind and r['moments']:opt.load_state_dict(v5.load_state(OUT/r['moments']))
        if op=='update':
            for group in opt.param_groups:group['lr']=self.lr*action['factor']
            for _ in range(5):
                opt.zero_grad(set_to_none=True)
                loss=ex.loss(None,step+1);loss.backward()
                for k,p in pars:
                    layer=int(k.split('.')[0])
                    if action['group']=='late' and layer not in LATE or action['group']=='early' and layer not in EARLY:
                        p.grad=None
                    if p.grad is not None and not bool(torch.isfinite(p.grad).all()):
                        raise FloatingPointError('Nonfinite v10 controller update')
                opt.step();step+=1
        elif op=='probe':
            gs=torch.autograd.grad(ex.loss(None,step+1),[p for _,p in pars])
            probe={key:num(torch.stack([g.norm().square() for (name,_),g in zip(pars,gs) if int(name.split('.')[0]) in ix]).sum().sqrt())
                   for key,ix in [('early_norm',EARLY),('late_norm',LATE)]}
        torch.mps.synchronize()
        row=self.commit(t,action,step,opt,time.perf_counter()-start,probe,kind)
        self.rows.append(row)
        if op=='stop' or t==24:self.finish('model_stop' if op=='stop' else 'budget')
        return row

    def finish(self,why):
        win=pick(self.rows)
        out=dict(id=self.tag,base=self.base,method=self.method,rep=self.rep,reason=why,decisions=self.rows[-1]['turn'],
                 updates=self.rows[-1]['step'],winner=win,all_prefixes=len(self.rows),normal_requests=len(list((self.folder/'calls').glob('*/attempt_1/dispatch.json'))))
        save(self.finished,out)
        return out


def parse(reply):
    try:
        a=json.loads(reply)
        if a in ({'op':'stop'},{'op':'probe'},{'op':'rollback'}):return a
        if not isinstance(a,dict) or set(a)!=set(('op','optimizer','group','factor')) or a['op']!='update':raise ValueError()
        if a['optimizer'] not in OPT or a['group'] not in ('all','early','late') or type(a['factor']) not in (int,float) or a['factor'] not in (.5,1,2):raise ValueError()
        return a
    except (ValueError,TypeError,KeyError):return {'op':'invalid'}


class Quota(RuntimeError):
    pass


def ask_one(folder,text):
    for i in (1,2):
        attempt=folder/f'attempt_{i}';response=attempt/'response.json'
        events=attempt/'provider.jsonl'
        if not response.exists() and (attempt/'dispatch.json').exists():
            # Never re-dispatch an action that might have reached the provider.
            raise Quota(f'Interrupted dispatch needs receipt reconciliation at {attempt.relative_to(OUT)}')
        if not response.exists() and len(list(MAIN.glob('tracks/*/*/calls/*/attempt_*/dispatch.json')))>=576:
            raise RuntimeError('Total provider budget exhausted')
        result=read(response) if response.exists() else transport.ask(attempt,text,timeout=180)
        if read(attempt/'request.json')['text']!=transport.PREFIX+text:raise RuntimeError('Transport prompt did not match visibility receipt')
        if result['raw_reply']:
            if result['tool_events']:return {'op':'invalid'}
            return parse(result['raw_reply'])
        details=' '.join(p.read_text(errors='replace')[-5000:] for p in (events,attempt/'provider.stderr') if p.exists()).lower()
        # Completed CLI and event stream are checked directly for a delayed completed message.
        for line in events.read_text(errors='replace').splitlines() if events.exists() else []:
            try:e=json.loads(line)
            except ValueError:continue
            item=e.get('item',{})
            if e.get('type')=='item.completed' and item.get('type')=='agent_message' and item.get('text'):
                return parse(item['text']) if not result['tool_events'] else {'op':'invalid'}
        quota=any(s in details for s in ('usage limit','usage_limit','quota exceeded','insufficient_quota','rate_limit_exceeded','try again at','rate limit reached','reached your limit'))
        if quota:
            marker=attempt/'quota_detected.json'
            if not marker.exists():
                save(marker,dict(at=time.time(),earliest_resume=time.time()+4*3600,message=details[-2600:]))
            if time.time()<read(marker)['earliest_resume']:
                raise Quota(f'Provider quota at {attempt.relative_to(OUT)}; prompt and dispatch retained, no waiting')
            if i==2:return None
        if i==2:return None
    return None


def run_matrix(decision):
    cfg=locked()
    if not decision['bases'] or decision['space']!='phase':raise ValueError('Unexpected recovery decision')
    lib=read(OLD/'memory/library.json');cat=read(OLD/'data/catalog.json')['tasks']
    if not all(cat[c['task']]['role']=='experience' and cat[c['task']].get('acquisition')!='LFP' for c in lib['rows']):
        raise ValueError('Historical memory contamination')
    rates={b:decision['results']['phase'][b]['winner']['lr'] for b in decision['bases']}
    lock=MAIN/'main_lock.json'
    meta=dict(rates=rates,bases=decision['bases'],space=decision['space'],matrix=cfg['matrix'],
        objective_sha=sha(CFG),numerical_source=sha(Path(__file__).with_name('experiment.py')),controller_source=sha(Path(__file__)),
        prompt_sha=sha(PROMPT),memory_sha=sha(OLD/'memory/library.json'),experience_records=len(lib['rows']),
        experience_tasks=sorted({r['task'] for r in lib['rows']}),concurrency=3,decision_sha=sha(OUT/'recovery/decision.json'),
        rule='if any cap exceeded use Adam late with half lr; else all Adam with calibrated lr, five updates. Adam/RMS/SGD torch defaults; Adam eps1e-8 betas .9/.999. No optional program.',
        optics='Q_seen closed for all actions',strict_json=True)
    if lock.exists() and read(lock)['definition']!=meta:raise ValueError('Main design changed')
    if not lock.exists():save(lock,dict(at=time.time(),definition=meta))
    start=time.time()
    exs={b:OpticalRun(b) for b in rates}
    trails=[];det=[]
    for b in rates:
        ref=decision['results']['phase'][b]['winner']
        track=Track(exs[b],'rule',None,rates[b],lib)
        while not track.finished.exists():track.advance(track.rule())
        det.append(read(track.finished))
        det.append(dict(id='Adam',method='Adam',base=b,rep=None,updates=120,decisions=0,all_prefixes=25,winner=ref,
            normal_requests=0,cost_reuse='identical start, optimizer, rate, action, minibatch order, objective and prefixes; same recovery trajectory'))
        trails.extend(Track(exs[b],m,r,rates[b],lib) for r in (1,2,3) for m in ('M0','M2'))
    stalled=[];pending={};failed_ids=set()
    with ThreadPoolExecutor(max_workers=3) as pool:
        while True:
            pending_tracks=set(pending.values())
            for tr in sorted(trails,key=lambda t:len(t.rows)):
                if len(pending)>=3 or stalled:break
                if tr.finished.exists() or tr in pending_tracks:continue
                folder,text=tr.action_prompt()
                fut=pool.submit(ask_one,folder,text);pending[fut]=tr
            if not pending:break
            done,_=wait(pending,return_when=FIRST_COMPLETED)
            for fut in done:
                tr=pending.pop(fut)
                try:a=fut.result()
                except Quota as exc:
                    stalled.append(dict(track=tr.id,turn=tr.rows[-1]['turn']+1,reason=str(exc)));continue
                if a is None:
                    tr.finish('failed_transport_after_single_retry');failed_ids.add(tr.id)
                    if len(failed_ids)>=3:stalled.append(dict(track=tr.id,reason='three independent exhausted transports'))
                else:tr.advance(a)
    if stalled:
        out=dict(status='blocked_resumable',at=time.time(),pending=stalled,completed=[t.id for t in trails if t.finished.exists()],
            requests=len(list(MAIN.glob('tracks/*/*/calls/*/attempt_1/dispatch.json'))),
            recovery='inspect listed transport receipts; after provider reset run resume. See README.')
        save(MAIN/'blocked_resumable.json',out)
        raise RuntimeError(json.dumps(out,ensure_ascii=False))
    rows=det+[read(tr.finished) for tr in trails]
    out=dict(scientific_stop=False,trials=rows,normal_requests=sum(r['normal_requests'] for r in rows),
        transport_dispatches=len(list(MAIN.glob('tracks/*/*/calls/*/attempt_*/dispatch.json'))),
        start=read(lock)['at'],completed=time.time(),last_executor_wall_seconds=time.time()-start,
        retained_bases=list(rates),scope=cfg['matrix'])
    save(MAIN/'complete.json',out);return out
