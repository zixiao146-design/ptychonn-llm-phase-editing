"""Bounded, ordered pilot stages. Selection is inaccessible until all candidates exist."""
import argparse
import json
from pathlib import Path
import sys
import time
import traceback
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
import yaml
from src.common import ROOT, seed_all, select_device, synchronize, write_json, sha256, object_hash, environment
from src.data import CachedDataset
from src.edit_space import PhaseEditor, validate_coefficients, coefficient_key, phase_from_responses, tensor_digest, TARGET
from src.edit_data import make_adaptation_split, prepare_subset, poisson_inputs, load_subset
from src.edit_pilot import CONFIG, setup, read_json, implementation_hashes, load_core, full_predict, metric_arrays, build_response_cache, load_response_cache, cache_predict, assert_predictions, save_candidate


def condition(cfg, subset, noisy=True):
    return {'subset':subset,'noise':cfg['noise'] if noisy else {'type':'clean'},'input_units':'base_v1_normalized_cache_before_wrapper'}


def no_selection(out):
    if (out/'selection').exists():raise RuntimeError('Selection already opened; no new candidates/settings allowed')


def require_engineering(out):
    if not read_json(out/'engineering/acceptance.json')['passed']:raise RuntimeError('Engineering gate failed')


def prepare():
    cfg,out,base,meta=setup();require_engineering(out);no_selection(out)
    write_json(out/'planned_configuration.json',cfg)
    split=make_adaptation_split(cfg,out);record=prepare_subset('fit',cfg,out,base,meta)
    print(json.dumps({'split_counts':split['pool_counts'],'minimum_separation_nm':split['minimum_separating_center_nm'],
                      'fit_preprocessing_seconds':record['seconds'],'selection_labels_opened':False}),flush=True)


def calibrate():
    cfg,out,base,meta=setup();require_engineering(out);no_selection(out)
    if (out/'locked_protocol.json').exists():raise RuntimeError('Protocol already locked')
    target=out/'calibration';target.mkdir(exist_ok=False);started=time.perf_counter()
    seed_all(base['seed']);device=select_device(cfg['device']);model=load_core(cfg,device)
    clean,a,p=load_subset(out,'fit');ids=np.load(out/'data/fit_ids.npy',allow_pickle=False)
    gain=meta['scales']['input_divisor'];scale=meta['scales']['amplitude_divisor']
    ca,cp,clean_seconds=full_predict(model,clean[:64],gain)
    clean_metrics=metric_arrays(ca,cp,a[:64],p[:64],scale);records=[]
    for k in cfg['noise']['candidate_k']:
        start=time.perf_counter();noisy=poisson_inputs(clean[:64],ids[:64],k,cfg,gain);noise_seconds=time.perf_counter()-start
        np.save(target/f'k_{k}_inputs.npy',noisy)
        pa,pp,seconds=full_predict(model,noisy,gain);metrics=metric_arrays(pa,pp,a[:64],p[:64],scale)
        increase=metrics['phase_circular_mae_rad']/clean_metrics['phase_circular_mae_rad']-1
        records.append({'k':k,'metrics':metrics,'relative_phase_mae_increase':increase,
                        'distance_to_target':abs(increase-cfg['noise']['target_relative_phase_mae_increase']),
                        'noise_seconds':noise_seconds,'full_forward_seconds':seconds,
                        'noisy_array_sha256':sha256(target/f'k_{k}_inputs.npy')})
    selected=min(records,key=lambda r:(r['distance_to_target'],-r['k']))['k']
    calibration={'fit_sample_ids':ids[:64].tolist(),'clean_metrics':clean_metrics,'clean_full_forward_seconds':clean_seconds,
                 'noise_levels':records,'selected_k':selected,'selection_rule':'minimum abs(relative_phase_MAE_increase - 0.30), then larger k',
                 'seconds':time.perf_counter()-started,'full_forward_sample_presentations':256,
                 'calibration_only_on_frozen_base':True,'selection_used':False,'test_used':False}
    write_json(target/'results.json',calibration)
    cfg['noise']['selected_k']=selected
    (ROOT/CONFIG).write_text(yaml.safe_dump(cfg,allow_unicode=True,sort_keys=False))
    write_json(out/'locked_protocol.json',{'configuration':cfg,'configuration_sha256':sha256(ROOT/CONFIG),
               'locked_unix':time.time(),'implementation_sha256':implementation_hashes(),
               'entrypoint_sha256':sha256(Path(__file__)),'base_bundle_sha256':sha256(out/'base_bundle.json'),
               'split_sha256':sha256(out/'data/split.json'),'calibration_sha256':sha256(target/'results.json'),
               'selection_policy':'minimum exact float64 accumulated periodic objective; baseline first then proposal order for exact ties',
               'candidate_generation_order':['llm','random','adam'],'scope':'One fit/selection pilot, not independent replications or final test'})
    print(json.dumps(calibration),flush=True)


def cache_fit():
    cfg,out,base,meta=setup(True);no_selection(out);require_engineering(out)
    clean,a,p=load_subset(out,'fit');ids=np.load(out/'data/fit_ids.npy',allow_pickle=False)
    gain=meta['scales']['input_divisor'];scale=meta['scales']['amplitude_divisor']
    start=time.perf_counter();noisy=poisson_inputs(clean,ids,cfg['noise']['selected_k'],cfg,gain)
    assert np.array_equal(noisy[:64],np.load(out/'calibration'/f"k_{cfg['noise']['selected_k']}_inputs.npy",allow_pickle=False))
    np.save(out/'data/fit/noisy.npy',noisy)
    write_json(out/'data/fit/noise_manifest.json',{'noise':cfg['noise'],'array_sha256':sha256(out/'data/fit/noisy.npy'),
               'clean_sha256':sha256(out/'data/fit/clean.npy'),'ids_sha256':sha256(out/'data/fit_ids.npy'),
               'implementation_sha256':sha256(ROOT/'src/edit_data.py'),'seconds':time.perf_counter()-start,
               'calibration_first64_exactly_reused':True,'regenerated_per_candidate':False})
    records={};metrics={};device=select_device(cfg['device'])
    for label,inputs,is_noisy in [('clean',clean,False),('noisy',noisy,True)]:
        records[label]=build_response_cache(out/'responses'/('fit_'+label),inputs,ids,condition(cfg,'fit',is_noisy),cfg,base,meta)
        cache,_=load_response_cache(out/'responses'/('fit_'+label),cfg,condition(cfg,'fit',is_noisy))
        pa,pp,seconds=cache_predict(cache,[1.]*8,device)
        diff=assert_predictions(np.asarray(cache['amplitude']),np.asarray(cache['base_phase']),pa,pp,cfg)
        metrics[label]=metric_arrays(np.asarray(cache['amplitude']),np.asarray(cache['base_phase']),a,p,scale)
        records[label]['identity_consistency']=diff;records[label]['identity_cache_seconds']=seconds
    write_json(out/'frozen_fit.json',{'coefficients':[1.]*8,'noisy':metrics['noisy'],'clean':metrics['clean'],'cache_records':records})
    print(json.dumps({'frozen_fit_noisy':metrics['noisy'],'frozen_fit_clean':metrics['clean']}),flush=True)


def records_for(out,method):
    folder=out/'methods'/method/'rounds'
    return [read_json(p) for p in sorted(folder.glob('*.json'))] if folder.exists() else []


def best_fit(out,method):
    best={'id':'frozen','coefficients':[1.]*8,'metrics':read_json(out/'frozen_fit.json')['noisy']}
    for record in records_for(out,method):
        if record['evaluated'] and record['fit_metrics']['phase_one_minus_cos']<best['metrics']['phase_one_minus_cos']:
            best={'id':record['candidate_id'],'coefficients':record['coefficients'],'metrics':record['fit_metrics']}
    return best


class CandidateRunner:
    def __init__(self):
        self.cfg,self.out,self.base,self.meta=setup(True);no_selection(self.out)
        self.device=select_device(self.cfg['device']);self.model=load_core(self.cfg,self.device);self.editor=PhaseEditor(self.model)
        self.inputs,self.a,self.p=load_subset(self.out,'fit',True)
        self.cache,self.cache_meta=load_response_cache(self.out/'responses/fit_noisy',self.cfg,condition(self.cfg,'fit'))
        ids=np.load(self.out/'data/fit_ids.npy',allow_pickle=False)
        if self.cache_meta['sample_ids']!=ids.tolist() or self.cache_meta['input_content_sha256']!=tensor_digest(torch.tensor(np.array(self.inputs))):
            raise RuntimeError('Fit cache/sample/input mismatch')
        self.scale=self.meta['scales']['amplitude_divisor'];self.gain=self.meta['scales']['input_divisor']

    def evaluate(self,method,number,values,extra=None):
        started=time.perf_counter();out=self.out;candidate_id=f'{method}_{number:02d}'
        record_path=out/'methods'/method/'rounds'/f'{number:02d}.json'
        if record_path.exists():raise RuntimeError('Proposal round already recorded')
        history=records_for(out,method)
        if number!=len(history)+1:raise RuntimeError('Rounds must be sequential')
        record={'candidate_id':candidate_id,'method':method,'round':number,'base_sha256':self.cfg['base_sha256'],
                'evaluated':False,'legal':False,'duplicate_of':None,'coefficients':values,**(extra or {})}
        try:
            coefficients=validate_coefficients(values);record['coefficients']=coefficients;record['legal']=True
        except ValueError as error:
            record['rejection_reason']=str(error)
            # Unserializable/nonfinite parsed values are retained in the original raw reply only.
            record['coefficients']=None
        if record['legal']:
            key=coefficient_key(coefficients)
            earlier={'frozen':coefficient_key([1.]*8)}
            earlier.update({r['candidate_id']:coefficient_key(r['coefficients']) for r in history if r['legal']})
            record['duplicate_of']=next((k for k,v in earlier.items() if v==key),None)
            if record['duplicate_of'] is None or method!='llm':
                effect=self.editor.apply(coefficients)
                ca,cp,cache_seconds=cache_predict(self.cache,coefficients,self.device,self.cfg['batch_size'])
                pa,pp,full_seconds=full_predict(self.model,self.inputs,self.gain,self.cfg['batch_size'])
                consistency=assert_predictions(pa,pp,ca,cp,self.cfg)
                amp_diff=float(np.max(np.abs(pa-np.asarray(self.cache['amplitude']))))
                if amp_diff>self.cfg['tolerance']['amplitude_max_abs_scaled']:raise RuntimeError('Amplitude changed across same noisy inputs')
                start=time.perf_counter();metrics=metric_arrays(pa,pp,self.a,self.p,self.scale);metric_seconds=time.perf_counter()-start
                if not all(np.isfinite(v) for v in metrics.values() if isinstance(v,(float,int))):raise FloatingPointError('Nonfinite fit metric')
                save_candidate(self.editor,out/'candidates'/candidate_id,effect,self.cfg)
                record.update({'evaluated':True,'effect':effect,'fit_metrics':metrics,'cache_full_consistency':consistency,
                    'same_input_amplitude_max_abs':amp_diff,'cache_forward_seconds':cache_seconds,'full_forward_seconds':full_seconds,
                    'metric_seconds':metric_seconds,'cache_sample_presentations':256,'full_forward_sample_presentations':256,
                    'candidate_checkpoint':str(Path('candidates')/candidate_id/'state_dict.pth')})
        self.editor.restore()
        assert all(tensor_digest(v)==self.editor.base_digests[k] for k,v in self.model.state_dict().items())
        best=best_fit(out,method)
        if record['evaluated'] and record['fit_metrics']['phase_one_minus_cos']<best['metrics']['phase_one_minus_cos']:
            best={'id':candidate_id,'coefficients':record['coefficients'],'metrics':record['fit_metrics']};record['improves_fit_incumbent']=True
        else:record['improves_fit_incumbent']=False
        record.update({'best_fit_so_far':best,'state_after':'exact_base_restored; candidate retained if evaluated',
                       'candidate_total_seconds':time.perf_counter()-started})
        write_json(record_path,record)
        return record


LLM_INSTRUCTIONS = '''你是本实验唯一的独立提案LLM，只负责返回八个数值，不使用任何工具、文件、代码执行、优化器或额外评价。不要请求或猜测其他方法、selection或测试信息。
八个系数依次乘以PtychoNN相位末卷积的输入通道组0–7、8–15、16–23、24–31、32–39、40–47、48–55、56–63的基础权重。每个候选始终相对同一W0，偏置和其他参数冻结。八个基础系数均为1，范围[0.8,1.2]。
目标是最小化256个fit样本全64×64、无掩膜无相位对齐的 mean(1-cos(预测相位-参考相位))，相位单位rad。你只能使用这里提供的基础fit表现以及你自己的历史提案/fit反馈。没有梯度、权重摘要或其他优化方法信息。
总共20轮，每轮只提出一个候选。非法或重复提案也消耗轮次。请只返回一个JSON对象，不使用Markdown代码块：{"coefficients":[八个数字],"reason":"简短提案理由"}。不要输出推导或隐藏思考过程。'''


def prompt(round_number):
    cfg,out,_,_=setup(True);no_selection(out)
    if (out/'methods/random').exists() or (out/'methods/adam').exists():raise RuntimeError('Other methods started before LLM completion')
    history=records_for(out,'llm')
    if round_number!=len(history)+1 or not 1<=round_number<=20:raise RuntimeError('Wrong LLM round')
    folder=out/'llm';folder.mkdir(exist_ok=True)
    path=folder/f'prompt_{round_number:02d}.json'
    if path.exists():raise RuntimeError('Prompt already issued')
    if round_number==1:
        text=LLM_INSTRUCTIONS+'\n第1/20轮。基础fit指标：'+json.dumps(read_json(out/'frozen_fit.json')['noisy'],ensure_ascii=False)
    else:
        r=history[-1]
        feedback={k:r.get(k) for k in ['round','coefficients','legal','duplicate_of','evaluated','fit_metrics','rejection_reason']}
        text=f'第{round_number}/20轮。上一轮fit反馈：'+json.dumps(feedback,ensure_ascii=False)+'\n当前fit最优（含全1基线）：'+json.dumps(best_fit(out,'llm'),ensure_ascii=False)+'\n请按既定规则仅返回本轮一个JSON提案。'
    write_json(path,{'round':round_number,'sent_text':text,'request_created_unix':time.time(),
                     'allowed_context':'fit baseline and own proposal/fit history only'})
    print(text,flush=True)


def llm_response(number,response_file):
    cfg,out,_,_=setup(True);request=read_json(out/'llm'/f'prompt_{number:02d}.json')
    raw=Path(response_file).read_text();received=time.time();parse_error=None
    try:
        parsed=json.loads(raw)
        if not isinstance(parsed,dict):raise ValueError('Expected JSON object')
        values=parsed.get('coefficients');reason=parsed.get('reason','')
    except (ValueError,TypeError) as error:parsed=None;values=None;reason='';parse_error=str(error)
    if number>20:raise RuntimeError('LLM budget exceeded')
    record=CandidateRunner().evaluate('llm',number,values,{'reason':reason,'raw_response_file':str(Path(response_file).relative_to(ROOT)),
        'raw_response_sha256':sha256(response_file),'prompt_file':str((out/'llm'/f'prompt_{number:02d}.json').relative_to(ROOT)),
        'parse_error':parse_error,'response_received_unix':received,
        'request_to_receipt_seconds':received-request['request_created_unix'],
        'wait_scope':'Includes proposal latency and orchestration until receipt, not provider-only inference time',
        'provider_model_version':'不可获取','provider_tokens':'不可获取','provider_cost':'不可获取'})
    print(json.dumps({k:record.get(k) for k in ['round','coefficients','legal','duplicate_of','evaluated','fit_metrics','best_fit_so_far']},ensure_ascii=False),flush=True)
    if number==20:
        all_records=records_for(out,'llm');assert len(all_records)==20
        write_json(out/'methods/llm/complete.json',{'rounds':20,'legal':sum(r['legal'] for r in all_records),
                   'evaluated':sum(r['evaluated'] for r in all_records),'duplicates':sum(r['duplicate_of'] is not None for r in all_records),
                   'finished_unix':time.time(),'selection_used':False})


def random_search():
    cfg,out,_,_=setup(True);no_selection(out)
    if not (out/'methods/llm/complete.json').exists():raise RuntimeError('LLM must finish first')
    if (out/'methods/random').exists():raise RuntimeError('Random search already started; do not redraw')
    runner=CandidateRunner();started=time.perf_counter();rng=np.random.default_rng(cfg['random']['seed'])
    proposals=rng.uniform(.8,1.2,size=(20,8)).tolist()
    write_json(out/'methods/random/predrawn_candidates.json',{'seed':cfg['random']['seed'],'coefficients':proposals})
    for i,values in enumerate(proposals,1):
        r=runner.evaluate('random',i,values)
        print(json.dumps({'method':'random','round':i,'objective':r['fit_metrics']['phase_one_minus_cos']}),flush=True)
    write_json(out/'methods/random/complete.json',{'candidates':20,'seconds':time.perf_counter()-started,'finished_unix':time.time(),'seed':cfg['random']['seed']})


def adam_search():
    cfg,out,_,_=setup(True);no_selection(out)
    if not (out/'methods/llm/complete.json').exists() or not (out/'methods/random/complete.json').exists():raise RuntimeError('LLM and random stages must finish first')
    if (out/'methods/adam').exists():raise RuntimeError('Adam already started; no restart')
    runner=CandidateRunner();folder=out/'methods/adam';folder.mkdir(parents=True);started=time.perf_counter();device=runner.device
    gains=torch.nn.Parameter(torch.ones(8,dtype=torch.float32,device=device))
    opt=torch.optim.Adam([gains],lr=cfg['adam']['learning_rate'],betas=tuple(cfg['adam']['betas']),eps=cfg['adam']['eps'],weight_decay=0)
    assert sum(p.numel() for g in opt.param_groups for p in g['params'])==8
    response=torch.tensor(np.array(runner.cache['responses']),device=device);reference=torch.tensor(np.array(runner.p),device=device)
    bias=np.array(runner.cache['bias']);chunk=cfg['adam']['accumulation_chunk'];update_seconds=0.;backwards=0
    for step in range(1,101):
        synchronize(device);start=time.perf_counter();opt.zero_grad(set_to_none=True);objective=0.
        for off in range(0,256,chunk):
            pp=phase_from_responses(response[off:off+chunk],gains,bias)
            loss=(1-torch.cos(pp-reference[off:off+chunk])).mean()*(len(pp)/256)
            loss.backward();backwards+=1;objective+=float(loss.detach())
        if gains.grad is None or not torch.isfinite(gains.grad).all():raise FloatingPointError('Invalid eight-gain gradient')
        grad=gains.grad.detach().cpu().tolist();opt.step()
        with torch.no_grad():gains.clamp_(.8,1.2)
        synchronize(device);seconds=time.perf_counter()-start;update_seconds+=seconds
        # Map FP32 endpoint encodings back to their exact declared decimal boundaries.
        values=[.8 if v<=float(np.float32(.8)) else 1.2 if v>=float(np.float32(1.2)) else float(v) for v in gains.detach().cpu().tolist()]
        event={'step':step,'objective_before_update':objective,'coefficients_after_projection':values,'gradient':grad,
               'seconds':seconds,'fit_samples':256,'backward_calls':256//chunk,'optimization_variables':8}
        with (folder/'updates.jsonl').open('a') as file:file.write(json.dumps(event)+'\n')
        if step%5==0:
            r=runner.evaluate('adam',step//5,values,{'optimizer_step':step})
            print(json.dumps({'method':'adam','step':step,'objective':r['fit_metrics']['phase_one_minus_cos']}),flush=True)
    write_json(folder/'complete.json',{'updates':100,'saved_candidates':20,'gradient_update_seconds':update_seconds,
          'backward_calls':backwards,'gradient_sample_presentations':25600,'optimization_variables':8,
          'seconds':time.perf_counter()-started,'finished_unix':time.time(),'no_gradients_to_core':not any(p.requires_grad for p in runner.model.parameters())})


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',required=True,
        choices=['prepare','calibrate','cache-fit','prompt','llm','random','adam','select','reload'])
    parser.add_argument('--round',type=int);parser.add_argument('--response');args=parser.parse_args()
    stages={'prepare':prepare,'calibrate':calibrate,'cache-fit':cache_fit,'random':random_search,'adam':adam_search,
            'select':select_candidates,'reload':reload_selected}
    try:
        if args.stage=='prompt':prompt(args.round)
        elif args.stage=='llm':llm_response(args.round,ROOT/args.response)
        else:stages[args.stage]()
    except BaseException:
        cfg,out,_,_=setup()
        with (out/'failures.jsonl').open('a') as file:file.write(json.dumps({'stage':args.stage,'time_unix':time.time(),'traceback':traceback.format_exc()})+'\n')
        raise


# Selection and reload definitions follow; no data is opened merely by import.
def select_candidates():
    cfg,out,base,meta=setup(True);no_selection(out)
    for method in ['llm','random','adam']:
        if not (out/'methods'/method/'complete.json').exists() or len(records_for(out,method))!=20:
            raise RuntimeError('All three sets of twenty proposal records must finish before selection')
    target=out/'selection';target.mkdir();started=time.perf_counter()
    write_json(target/'opened.json',{'opened_unix':time.time(),'candidate_counts':{m:len(records_for(out,m)) for m in ['llm','random','adam']},
            'locked_protocol_sha256':sha256(out/'locked_protocol.json'),'no_more_proposals':True})
    prepare_subset('selection',cfg,out,base,meta)
    clean,a,p=load_subset(out,'selection');ids=np.load(out/'data/selection_ids.npy',allow_pickle=False)
    start=time.perf_counter();noisy=poisson_inputs(clean,ids,cfg['noise']['selected_k'],cfg,meta['scales']['input_divisor'])
    np.save(out/'data/selection/noisy.npy',noisy)
    write_json(out/'data/selection/noise_manifest.json',{'noise':cfg['noise'],'seconds':time.perf_counter()-start,
        'array_sha256':sha256(out/'data/selection/noisy.npy'),'clean_sha256':sha256(out/'data/selection/clean.npy'),
        'ids_sha256':sha256(out/'data/selection_ids.npy'),'implementation_sha256':sha256(ROOT/'src/edit_data.py'),
        'sample_generation_order':'locked selection_ids.npy order; per-ID SeedSequence','regenerated_per_candidate':False})
    build_response_cache(out/'responses/selection_noisy',noisy,ids,condition(cfg,'selection'),cfg,base,meta)
    cache,_=load_response_cache(out/'responses/selection_noisy',cfg,condition(cfg,'selection'))
    device=select_device(cfg['device']);scale=meta['scales']['amplitude_divisor'];model=load_core(cfg,device);editor=PhaseEditor(model)
    pa,pp,seconds=cache_predict(cache,[1.]*8,device);frozen=metric_arrays(pa,pp,a,p,scale)
    assert_predictions(np.asarray(cache['amplitude']),np.asarray(cache['base_phase']),pa,pp,cfg)
    baseline={'candidate_id':'frozen','coefficients':[1.]*8,'selection_metrics':frozen,'cache_seconds':seconds,
              'fit_metrics':read_json(out/'frozen_fit.json')['noisy'],'cache_sample_presentations':256}
    evaluated=[baseline];selected={}
    for method in ['frozen','llm','random','adam']:
        options=[baseline]
        if method!='frozen':
            history=records_for(out,method);fit_by_id={'frozen':baseline['fit_metrics']}
            for record in history:
                if not record['legal']:continue
                fit=record.get('fit_metrics',fit_by_id.get(record['duplicate_of']))
                if fit is None:raise RuntimeError('Missing fit evidence for valid candidate')
                fit_by_id[record['candidate_id']]=fit
                ca,cp,seconds=cache_predict(cache,record['coefficients'],device)
                metrics=metric_arrays(ca,cp,a,p,scale)
                result={'candidate_id':record['candidate_id'],'coefficients':record['coefficients'],
                        'selection_metrics':metrics,'fit_metrics':fit,'cache_seconds':seconds,'cache_sample_presentations':256}
                options.append(result);evaluated.append(result)
        # Python min is stable: all-one fallback first; other candidates in fixed proposal order.
        best=min(options,key=lambda r:r['selection_metrics']['phase_one_minus_cos'])
        effect=editor.apply(best['coefficients']);save_candidate(editor,out/'selected'/method,effect,cfg);editor.restore()
        ca,cp,_=cache_predict(cache,best['coefficients'],device)
        np.savez_compressed(out/'selected'/method/'expected_noisy_selection.npz',amplitude=ca,phase=cp,sample_ids=ids)
        selected[method]={**best,'checkpoint':str(Path('selected')/method/'state_dict.pth'),'effect':effect}
        write_json(target/(method+'_candidates.json'),options)
    write_json(target/'results.json',{'selected':selected,'candidate_evaluations':evaluated,
              'cache_evaluation_calls':len(evaluated),'cache_sample_presentations':256*len(evaluated),
              'cache_forward_seconds':sum(v['cache_seconds'] for v in evaluated),
              'seconds':time.perf_counter()-started,'selection_not_sent_to_proposer':True,'candidates_closed':True})
    print(json.dumps({'selected':{k:{'candidate_id':v['candidate_id'],'coefficients':v['coefficients'],'selection_metrics':v['selection_metrics']} for k,v in selected.items()}}),flush=True)


def reload_selected():
    cfg,out,base,meta=setup(True);selection=read_json(out/'selection/results.json')
    if (out/'reload_report.json').exists():raise RuntimeError('Fresh reload already recorded')
    device=select_device(cfg['device']);scale=meta['scales']['amplitude_divisor'];gain=meta['scales']['input_divisor'];started=time.perf_counter()
    sx,sa,sp=load_subset(out,'selection',True);cx,_,_=load_subset(out,'selection')
    dev=CachedDataset(base,'dev');dx=np.asarray(dev.x)[:,None];da=np.asarray(dev.a)[:,None];dp=np.asarray(dev.p)[:,None]
    contexts={'selection_noisy':(sx,sa,sp),'selection_clean':(cx,sa,sp),'development_clean':(dx,da,dp)}
    result={};frozen_outputs={};total_seconds=0.;total_samples=0
    for method,picked in selection['selected'].items():
        folder=out/'selected'/method;info=read_json(folder/'inference.json')
        if sha256(folder/'state_dict.pth')!=info['checkpoint_sha256']:raise RuntimeError('Saved candidate checksum mismatch')
        model=load_core(cfg,device,folder/'state_dict.pth')
        if tensor_digest(model.state_dict()[TARGET])!=picked['effect']['target_sha256']:raise RuntimeError('Wrong candidate target tensor')
        baseline_model=load_core(cfg,device);baseline_editor=PhaseEditor(baseline_model)
        if not all(tensor_digest(v)==baseline_editor.base_digests[k] for k,v in model.state_dict().items() if k!=TARGET):
            raise RuntimeError('Noneditable tensor changed in candidate checkpoint')
        expected=np.load(folder/'expected_noisy_selection.npz',allow_pickle=False);result[method]={}
        for label,(x,a,p) in contexts.items():
            pa,pp,seconds=full_predict(model,x,gain,cfg['batch_size']);total_seconds+=seconds;total_samples+=len(x)
            metrics=metric_arrays(pa,pp,a,p,scale)
            if method=='frozen':frozen_outputs[label]=pa
            amplitude_delta=float(np.max(np.abs(pa-frozen_outputs[label])))
            if amplitude_delta>cfg['tolerance']['amplitude_max_abs_scaled']:raise RuntimeError('Phase edit affected amplitude')
            entry={'metrics':metrics,'full_forward_seconds':seconds,'sample_presentations':len(x),'amplitude_max_abs_vs_frozen':amplitude_delta}
            if label=='selection_noisy':
                entry['full_reload_vs_cached']=assert_predictions(pa,pp,expected['amplitude'],expected['phase'],cfg)
                deviations={k:abs(metrics[k]-picked['selection_metrics'][k]) for k in ['phase_one_minus_cos','phase_circular_mae_rad','amplitude_mae','complex_relative_l2']}
                if max(deviations.values())>cfg['tolerance']['metric_abs']:raise RuntimeError('Reload metrics differ beyond tolerance')
                entry['metric_absolute_deviations']=deviations
            if label.startswith('selection'):
                np.savez_compressed(folder/(label+'_outputs.npz'),amplitude=pa,phase=pp)
            result[method][label]=entry
    report={'methods':result,'independent_process_reload':True,'passed':True,'seconds':time.perf_counter()-started,
            'full_forward_seconds':total_seconds,'full_forward_sample_presentations':total_samples,
            'environment':environment(device),'clean_results_used_for_selection':False,'test_accessed':False}
    write_json(out/'reload_report.json',report);print(json.dumps(report),flush=True)


if __name__=='__main__':main()
