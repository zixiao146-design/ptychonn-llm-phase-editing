"""Formal stages; one explicit run per process, one sequential shared MPS evaluator."""
import argparse
import json
import sys
import time
import traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from src.formal import *
from src.edit_pilot import full_predict,save_candidate
from scripts.run_editing_pilot import condition,records_for

def select_candidates(run_id):
    cfg,out,base,meta=context(run_id)
    if (out/'selection/results.json').exists():return read_json(out/'selection/results.json')
    if not all_complete(['llm','random','adam']):raise RuntimeError('All formal candidates must finish before selection')
    if not (OUT/'selection_opened.json').exists():write_json(OUT/'selection_opened.json',{'opened_unix':time.time(),'all_candidates_complete':True})
    if (out/'selection').exists():
        backup=out/'interruptions'/str(time.time_ns());backup.mkdir(parents=True)
        (out/'selection').rename(backup/'selection')
        if (out/'selected').exists():(out/'selected').rename(backup/'selected')
        event('selection_resumed_same_immutable_candidates',run_id)
    for method in ['llm','random','adam']:
        if not (out/'methods'/method/'complete.json').exists() or len(records_for(out,method))!=20:
            raise RuntimeError('All three sets of twenty proposal records must finish before selection')
    target=out/'selection';target.mkdir();started=time.perf_counter()
    write_json(target/'opened.json',{'opened_unix':time.time(),'candidate_counts':{m:len(records_for(out,m)) for m in ['llm','random','adam']},
            'locked_protocol_sha256':sha256(out/'locked_protocol.json'),'no_more_proposals':True})
    if not (out/'data/selection/manifest.json').exists():prepare_subset('selection',cfg,out,base,meta)
    clean,a,p=load_subset(out,'selection');ids=np.load(out/'data/selection_ids.npy',allow_pickle=False)
    start=time.perf_counter();noisy=poisson_inputs(clean,ids,cfg['noise']['selected_k'],cfg,meta['scales']['input_divisor'])
    np.save(out/'data/selection/noisy.npy',noisy)
    write_json(out/'data/selection/noise_manifest.json',{'noise':cfg['noise'],'seconds':time.perf_counter()-start,
        'array_sha256':sha256(out/'data/selection/noisy.npy'),'clean_sha256':sha256(out/'data/selection/clean.npy'),
        'ids_sha256':sha256(out/'data/selection_ids.npy'),'implementation_sha256':sha256(ROOT/'src/edit_data.py'),
        'sample_generation_order':'locked selection_ids.npy order; per-ID SeedSequence','regenerated_per_candidate':False})
    if not (out/'responses/selection_noisy/manifest.json').exists():build_response_cache(out/'responses/selection_noisy',noisy,ids,condition(cfg,'selection'),cfg,base,meta)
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
    return {'selected':{k:{'candidate_id':v['candidate_id'],'coefficients':v['coefficients'],'selection_metrics':v['selection_metrics']} for k,v in selected.items()}}


def reload_selected(run_id):
    cfg,out,base,meta=context(run_id);selection=read_json(out/'selection/results.json')
    if (out/'reload_report.json').exists():return read_json(out/'reload_report.json')
    device=select_device(cfg['device']);scale=meta['scales']['amplitude_divisor'];gain=meta['scales']['input_divisor'];started=time.perf_counter()
    sx,sa,sp=load_subset(out,'selection',True);cx,_,_=load_subset(out,'selection')
    contexts={'selection_noisy':(sx,sa,sp),'selection_clean':(cx,sa,sp)}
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
    write_json(out/'reload_report.json',report);return {'run_id':run_id,'passed':True,'seconds':report['seconds']}




def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',required=True,choices=['init','prepare','prompt','llm','random','adam','select','reload','seal'])
    parser.add_argument('--run',choices=RUNS);parser.add_argument('--round',type=int);args=parser.parse_args()
    if args.stage not in ['init','seal'] and args.run is None:parser.error('--run is required')
    started=time.perf_counter();event('stage_started',args.run,stage=args.stage,round=args.round)
    try:
        if args.stage=='init':result=lock_protocol()
        elif args.stage=='seal':result=seal_selected()
        elif args.stage=='prompt':result=prompt(args.run,args.round)
        elif args.stage=='llm':result=accept_reply(args.run,args.round)
        else:result={'prepare':prepare,'random':random_search,'adam':adam_search,'select':select_candidates,'reload':reload_selected}[args.stage](args.run)
        event('stage_completed',args.run,stage=args.stage,round=args.round,seconds=time.perf_counter()-started)
        print(result if isinstance(result,str) else json.dumps(result,ensure_ascii=False),flush=True)
    except BaseException:
        event('stage_failed',args.run,stage=args.stage,round=args.round,traceback=traceback.format_exc(),seconds=time.perf_counter()-started)
        raise

if __name__=='__main__':main()
