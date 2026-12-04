"""Three isolated formal runs, reusing the verified pilot numerical implementation."""
import copy
import json
from pathlib import Path
import time
import numpy as np
import torch
from .common import ROOT, read_config, write_json, sha256, object_hash, select_device, synchronize, environment
from .engine import atomic_torch_save
from .edit_space import PhaseEditor, tensor_digest, TARGET, phase_from_responses
from .edit_data import make_adaptation_split, prepare_subset, load_subset, poisson_inputs
from .edit_pilot import read_json, load_core, build_response_cache, load_response_cache, cache_predict, metric_arrays, assert_predictions
from scripts import run_editing_pilot as pilot

CONFIG='configs/editing_formal_v1.yaml'
OUT=ROOT/'runs/editing_formal_v1'
RUNS=('R1','R2','R3')
SOURCES=['src/formal.py','scripts/run_formal.py','scripts/evaluate_formal_test.py',
         'scripts/run_editing_pilot.py','src/edit_space.py','src/edit_data.py','src/edit_pilot.py',
         'src/model.py','src/base_r1.py','src/metrics.py','src/common.py','src/engine.py']


def event(kind,run_id=None,**details):
    OUT.mkdir(exist_ok=True)
    with (OUT/'events.jsonl').open('a') as f:
        f.write(json.dumps({'time_unix':time.time(),'event':kind,'run_id':run_id,**details},ensure_ascii=False)+'\n')


def config_for(run_id):
    if run_id not in RUNS:raise ValueError('Unknown formal run')
    cfg=copy.deepcopy(read_config(CONFIG));seeds=cfg['repeats'][run_id]
    cfg['run_id']=run_id;cfg['run_dir']=str(Path(cfg['run_dir'])/run_id)
    cfg['adaptation']['fit_seed']=seeds['fit_seed'];cfg['adaptation']['selection_seed']=seeds['selection_seed']
    cfg['random']['seed']=seeds['random_seed'];cfg['noise']['seed']=seeds['noise_seed']
    return cfg


def verify_lock():
    lock=read_json(OUT/'locked_protocol.json')
    if read_config(CONFIG)!=lock['configuration'] or sha256(ROOT/CONFIG)!=lock['configuration_sha256']:
        raise RuntimeError('Formal configuration changed after lock')
    for p,h in lock['implementation_sha256'].items():
        if sha256(ROOT/p)!=h:raise RuntimeError('Locked implementation changed: '+p)
    if sha256(OUT/'base_bundle.json')!=lock['base_bundle_sha256']:raise RuntimeError('Base bundle changed')
    if sha256(ROOT/lock['configuration']['base_checkpoint'])!=lock['configuration']['base_sha256']:
        raise RuntimeError('Base checkpoint changed')
    return lock


def context(run_id,locked=True):
    if locked:verify_lock()
    cfg=config_for(run_id);out=ROOT/cfg['run_dir'];base=read_config(cfg['base_config'])
    meta=read_json(ROOT/base['data']['cache_dir']/'manifest.json')
    if object_hash({'data':base['data'],'split':base['split'],'seed':base['seed']})!=meta['config_hash']:
        raise RuntimeError('Base config/cache mismatch')
    if meta['scales']['input_divisor']!=14135.9765625 or meta['scales']['amplitude_divisor']!=0.17559166699647905:
        raise RuntimeError('Base scales changed')
    return cfg,out,base,meta


def all_complete(methods):
    return all((OUT/r/'methods'/m/'complete.json').exists() and len(pilot.records_for(OUT/r,m))==20
               for r in RUNS for m in methods)


def candidate_gate():
    if (OUT/'selection_opened.json').exists() or (OUT/'test').exists():
        raise RuntimeError('Formal candidate generation has closed')


def lock_protocol():
    if (OUT/'locked_protocol.json').exists():raise RuntimeError('Protocol already locked')
    cfg=read_config(CONFIG)
    assert cfg['noise']['selected_k']==.01 and cfg['noise']['candidate_k'].index(.01)==1
    assert cfg['base_sha256']=='073a3b5bd1f0c2c34440ea268618716da63610c20c43482625f98b3a7e20bd60'
    assert sha256(ROOT/cfg['base_checkpoint'])==cfg['base_sha256']
    if not read_json(ROOT/'runs/editing_pilot_r1/engineering/acceptance.json')['passed']:
        raise RuntimeError('Inherited engineering not accepted')
    bundle=read_json(ROOT/'runs/editing_pilot_r1/base_bundle.json')
    assert bundle['checkpoint_sha256']==cfg['base_sha256']
    assert sha256(ROOT/cfg['base_config'])==bundle['config_sha256']
    assert sha256(ROOT/bundle['cache_manifest'])==bundle['cache_manifest_sha256']
    write_json(OUT/'base_bundle.json',bundle)
    for r in RUNS:
        c,o,_,_=context(r,False);o.mkdir(exist_ok=False);write_json(o/'configuration.json',c)
    write_json(OUT/'locked_protocol.json',{'configuration':cfg,'configuration_sha256':sha256(ROOT/CONFIG),
        'run_configurations':{r:config_for(r) for r in RUNS},'locked_unix':time.time(),
        'implementation_sha256':{p:sha256(ROOT/p) for p in SOURCES},'base_bundle_sha256':sha256(OUT/'base_bundle.json'),
        'prompt_template':pilot.LLM_INSTRUCTIONS,'subsequent_feedback_fields':['round','coefficients','legal','duplicate_of','evaluated','fit_metrics','rejection_reason','own_fit_incumbent'],
        'prompt_isolation':'fork_turns=none; each run sees own fit baseline/history only; no tools or files',
        'generation_order':'all 3 LLM runs -> random and Adam for all runs -> all selections -> seal -> unified test',
        'selection_rule':'min periodic objective; exact ties frozen first then proposal order',
        'final_test':cfg['final_test'],'replication_unit':cfg['scope'],
        'inherited_engineering_sha256':sha256(ROOT/'runs/editing_pilot_r1/engineering/acceptance.json')})
    event('protocol_locked',configuration_sha256=sha256(ROOT/CONFIG))


def prepare(run_id):
    cfg,out,base,meta=context(run_id);candidate_gate();started=time.perf_counter()
    if (out/'prepared.json').exists():return read_json(out/'prepared.json')
    if not (out/'data/split.json').exists():make_adaptation_split(cfg,out)
    if not (out/'data/fit/manifest.json').exists():prepare_subset('fit',cfg,out,base,meta)
    clean,a,p=load_subset(out,'fit');ids=np.load(out/'data/fit_ids.npy',allow_pickle=False)
    target=out/'data/fit/noisy.npy'
    if not target.exists():
        t=time.perf_counter();noisy=poisson_inputs(clean,ids,.01,cfg,meta['scales']['input_divisor']);np.save(target,noisy)
        write_json(out/'data/fit/noise_manifest.json',{'seconds':time.perf_counter()-t,'noise':cfg['noise'],
            'array_sha256':sha256(target),'clean_sha256':sha256(out/'data/fit/clean.npy'),'ids_sha256':sha256(out/'data/fit_ids.npy'),
            'implementation_sha256':sha256(ROOT/'src/edit_data.py'),'regenerated_per_candidate':False})
    noisy=np.load(target,mmap_mode='r',allow_pickle=False);metrics={};cache_records={};device=select_device(cfg['device'])
    for label,inputs,is_noisy in [('clean',clean,False),('noisy',noisy,True)]:
        path=out/'responses'/('fit_'+label);cond=pilot.condition(cfg,'fit',is_noisy)
        if not (path/'manifest.json').exists():build_response_cache(path,inputs,ids,cond,cfg,base,meta)
        cache,record=load_response_cache(path,cfg,cond)
        pa,pp,seconds=cache_predict(cache,[1.]*8,device)
        diff=assert_predictions(np.asarray(cache['amplitude']),np.asarray(cache['base_phase']),pa,pp,cfg)
        metrics[label]=metric_arrays(np.asarray(cache['amplitude']),np.asarray(cache['base_phase']),a,p,meta['scales']['amplitude_divisor'])
        cache_records[label]={**record,'identity_consistency':diff,'identity_cache_seconds':seconds}
    write_json(out/'frozen_fit.json',{'coefficients':[1.]*8,**metrics,'cache_records':cache_records})
    result={'seconds':time.perf_counter()-started,'selection_labels_opened':False,'environment':environment(device)}
    write_json(out/'prepared.json',result);event('fit_prepared',run_id)
    return result


class Runner(pilot.CandidateRunner):
    def __init__(self,run_id):
        self.cfg,self.out,self.base,self.meta=context(run_id);candidate_gate()
        self.device=select_device(self.cfg['device']);self.model=load_core(self.cfg,self.device);self.editor=PhaseEditor(self.model)
        self.inputs,self.a,self.p=load_subset(self.out,'fit',True)
        self.cache,self.cache_meta=load_response_cache(self.out/'responses/fit_noisy',self.cfg,pilot.condition(self.cfg,'fit'))
        ids=np.load(self.out/'data/fit_ids.npy',allow_pickle=False)
        if self.cache_meta['sample_ids']!=ids.tolist() or self.cache_meta['input_content_sha256']!=tensor_digest(torch.tensor(np.array(self.inputs))):
            raise RuntimeError('Wrong run cache/sample/input')
        self.scale=self.meta['scales']['amplitude_divisor'];self.gain=self.meta['scales']['input_divisor']

    def evaluate(self,method,number,values,extra=None):
        candidate_gate();path=self.out/'methods'/method/'rounds'/f'{number:02d}.json'
        if path.exists():
            old=read_json(path)
            if old['coefficients']!=values:raise RuntimeError('Cannot replace an evaluated round')
            return old
        partial=self.out/'candidates'/f'{method}_{number:02d}'
        if partial.exists():
            dest=self.out/'interruptions'/f'{method}_{number:02d}_{time.time_ns()}'
            dest.parent.mkdir(exist_ok=True);partial.rename(dest)
            event('partial_candidate_preserved_before_same_candidate_retry',self.cfg['run_id'],path=str(dest.relative_to(ROOT)))
        record=super().evaluate(method,number,values,{'run_id':self.cfg['run_id'],**(extra or {})})
        event('candidate_recorded',self.cfg['run_id'],method=method,round=number,evaluated=record['evaluated'])
        return record


def prompt(run_id,number):
    cfg,out,_,_=context(run_id);candidate_gate()
    if any((OUT/r/'methods'/m).exists() for r in RUNS for m in ['random','adam']):raise RuntimeError('Other optimizers have started')
    history=pilot.records_for(out,'llm')
    if number!=len(history)+1 or not 1<=number<=20:raise RuntimeError('Wrong sequential round')
    path=out/'llm'/f'prompt_{number:02d}.json'
    if path.exists():return read_json(path)['sent_text']
    if number==1:
        text=pilot.LLM_INSTRUCTIONS+f'\n正式重复{run_id}，第1/20轮。基础fit指标：'+json.dumps(read_json(out/'frozen_fit.json')['noisy'],ensure_ascii=False)
    else:
        record=history[-1]
        feedback={k:record.get(k) for k in ['round','coefficients','legal','duplicate_of','evaluated','fit_metrics','rejection_reason']}
        text=f'正式重复{run_id}，第{number}/20轮。上一轮fit反馈：'+json.dumps(feedback,ensure_ascii=False)+'\n当前fit最优（含全1基线）：'+json.dumps(pilot.best_fit(out,'llm'),ensure_ascii=False)+'\n请按既定规则仅返回本轮一个JSON提案。'
    write_json(path,{'run_id':run_id,'round':number,'sent_text':text,'request_created_unix':time.time(),'allowed_context':'own fit only'})
    event('prompt_created',run_id,round=number)
    return text


def accept_reply(run_id,number):
    cfg,out,_,_=context(run_id);path=out/'llm'/f'response_{number:02d}.txt';request=read_json(out/'llm'/f'prompt_{number:02d}.json')
    assert request['run_id']==run_id and request['round']==number
    raw=path.read_text();received=time.time();error=None
    try:
        parsed=json.loads(raw)
        if not isinstance(parsed,dict):raise ValueError('Expected JSON object')
        values=parsed.get('coefficients');reason=parsed.get('reason','')
    except (ValueError,TypeError) as e:values=None;reason='';error=str(e)
    r=Runner(run_id).evaluate('llm',number,values,{'reason':reason,'raw_response_file':str(path.relative_to(ROOT)),
        'raw_response_sha256':sha256(path),'prompt_file':str((out/'llm'/f'prompt_{number:02d}.json').relative_to(ROOT)),
        'parse_error':error,'response_received_unix':received,'request_to_receipt_seconds':received-request['request_created_unix'],
        'wait_scope':'orchestration included; not provider-only latency','provider_model_version':'不可获取','provider_tokens':'不可获取','provider_cost':'不可获取'})
    if number==20:
        rows=pilot.records_for(out,'llm');assert len(rows)==20
        write_json(out/'methods/llm/complete.json',{'rounds':20,'evaluated':sum(x['evaluated'] for x in rows),'finished_unix':time.time(),'selection_used':False})
        event('llm_completed',run_id)
    return {k:r.get(k) for k in ['run_id','round','coefficients','legal','duplicate_of','evaluated','fit_metrics','best_fit_so_far']}


def random_search(run_id):
    cfg,out,_,_=context(run_id);candidate_gate()
    if not all_complete(['llm']):raise RuntimeError('All three LLM runs must complete first')
    folder=out/'methods/random'
    if (folder/'complete.json').exists():return read_json(folder/'complete.json')
    runner=Runner(run_id);started=time.perf_counter();path=folder/'predrawn_candidates.json'
    values=np.random.default_rng(cfg['random']['seed']).uniform(.8,1.2,(20,8)).tolist()
    if path.exists():assert read_json(path)['coefficients']==values
    else:write_json(path,{'seed':cfg['random']['seed'],'coefficients':values})
    for i in range(len(pilot.records_for(out,'random')),20):runner.evaluate('random',i+1,values[i])
    result={'candidates':20,'seconds_this_invocation':time.perf_counter()-started,'finished_unix':time.time(),'seed':cfg['random']['seed']}
    write_json(folder/'complete.json',result);event('random_completed',run_id);return result


def adam_search(run_id):
    cfg,out,_,_=context(run_id);candidate_gate()
    if not all_complete(['llm']):raise RuntimeError('All LLM runs must finish first')
    folder=out/'methods/adam'
    if (folder/'complete.json').exists():return read_json(folder/'complete.json')
    runner=Runner(run_id);folder.mkdir(exist_ok=True);started=time.perf_counter();device=runner.device
    gains=torch.nn.Parameter(torch.ones(8,dtype=torch.float32,device=device))
    opt=torch.optim.Adam([gains],lr=.01,betas=(.9,.999),eps=1e-8,weight_decay=0)
    assert sum(p.numel() for g in opt.param_groups for p in g['params'])==8
    path=folder/'resume.pth';step0=0;history=[]
    if path.exists():
        saved=torch.load(path,map_location=device,weights_only=True);step0=saved['step'];history=saved['history']
        with torch.no_grad():gains.copy_(saved['gains'])
        opt.load_state_dict(saved['optimizer']);event('adam_resumed',run_id,after_step=step0)
    # Recover any checkpointed update whose saved-candidate evaluation was interrupted.
    for item in history:
        if item['step']%5==0 and not (folder/'rounds'/f"{item['step']//5:02d}.json").exists():
            runner.evaluate('adam',item['step']//5,item['coefficients_after_projection'],{'optimizer_step':item['step']})
    response=torch.tensor(np.array(runner.cache['responses']),device=device);reference=torch.tensor(np.array(runner.p),device=device);bias=np.array(runner.cache['bias'])
    for step in range(step0+1,101):
        synchronize(device);t=time.perf_counter();opt.zero_grad(set_to_none=True);objective=0.
        for off in range(0,256,32):
            pp=phase_from_responses(response[off:off+32],gains,bias)
            loss=(1-torch.cos(pp-reference[off:off+32])).mean()/8;loss.backward();objective+=float(loss.detach())
        if gains.grad is None or not torch.isfinite(gains.grad).all():raise FloatingPointError('Invalid gain gradient')
        grad=gains.grad.detach().cpu().tolist();opt.step()
        with torch.no_grad():gains.clamp_(.8,1.2)
        synchronize(device);seconds=time.perf_counter()-t
        values=[.8 if v<=float(np.float32(.8)) else 1.2 if v>=float(np.float32(1.2)) else float(v) for v in gains.detach().cpu().tolist()]
        history.append({'step':step,'objective_before_update':objective,'coefficients_after_projection':values,'gradient':grad,
                        'seconds':seconds,'fit_samples':256,'backward_calls':8,'optimization_variables':8})
        atomic_torch_save({'step':step,'gains':gains.detach().cpu(),'optimizer':opt.state_dict(),'history':history},path)
        if step%5==0:runner.evaluate('adam',step//5,values,{'optimizer_step':step})
    (folder/'updates.jsonl').write_text(''.join(json.dumps(h)+'\n' for h in history))
    result={'updates':100,'saved_candidates':20,'gradient_update_seconds':sum(h['seconds'] for h in history),
        'backward_calls':800,'gradient_sample_presentations':25600,'optimization_variables':8,'seconds_this_invocation':time.perf_counter()-started,
        'finished_unix':time.time(),'no_gradients_to_core':not any(p.requires_grad for p in runner.model.parameters())}
    write_json(folder/'complete.json',result);event('adam_completed',run_id);return result


def seal_selected():
    verify_lock()
    if not all_complete(['llm','random','adam']):raise RuntimeError('Candidates incomplete')
    files={}
    for r in RUNS:
        out=OUT/r
        if not read_json(out/'reload_report.json')['passed']:raise RuntimeError('Reload failed')
        for p in [out/'selection/results.json',out/'reload_report.json',*sorted((out/'selected').rglob('*'))]:
            if p.is_file():files[str(p.relative_to(ROOT))]=sha256(p)
    path=OUT/'selected_seal.json'
    if path.exists():
        if read_json(path)['files']!=files:raise RuntimeError('Selected seal changed')
        return
    write_json(path,{'sealed_unix':time.time(),'files':files,'protocol_sha256':sha256(OUT/'locked_protocol.json'),'test_not_opened':not (OUT/'test').exists()})
    event('all_selected_models_sealed',file_count=len(files))
