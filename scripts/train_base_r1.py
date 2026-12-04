"""One bounded repaired base run, gated by a successful four-sample control."""
import argparse
import json
from pathlib import Path
import sys
import time
import traceback
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.common import ROOT,read_config,write_json,sha256,object_hash,seed_all,select_device,environment,synchronize
from src.model import PtychoNN
from src.base_r1 import FixedInputScale,input_multiplier
from src.data import CachedDataset,loader
from src.engine import evaluate,mean_predictor,evaluate_mean,cpu_state_dict,atomic_torch_save,append_event,training_epoch
import numpy as np
import torch

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',default='configs/base_repaired_r1.yaml')
    parser.add_argument('--resume',action='store_true');args=parser.parse_args()
    cfg=read_config(args.config);out=ROOT/'runs/base_repaired_r1'
    if out.exists() and any(out.iterdir()) and not args.resume:raise RuntimeError('Run exists; preserve records, use --resume')
    out.mkdir(parents=True,exist_ok=True)
    try:
        seed_all(cfg['seed']);device=select_device(cfg['train']['device'])
        train=CachedDataset(cfg,'train');dev=CachedDataset(cfg,'dev');cache_hash=sha256(train.cache/'manifest.json')
        gate_path=ROOT/cfg['diagnosis_gate'];gate=json.loads(gate_path.read_text())
        if not gate['input_related_learning_gate_passed']:raise RuntimeError('Input-dependent learning gate failed')
        gain=input_multiplier(cfg,train.meta)
        if gate['candidate']['input_multiplier']!=gain:raise RuntimeError('Gate/input policy mismatch')
        initial=ROOT/cfg['initial_state_dict'];initial_hash=sha256(initial)
        if initial_hash!=gate['initial_sha256']:raise RuntimeError('Initialization differs from diagnosis')
        model=PtychoNN().to(device);model.load_state_dict(torch.load(initial,map_location='cpu',weights_only=True))
        predictor=FixedInputScale(model,gain)
        optimizer=torch.optim.Adam(model.parameters(),lr=cfg['train']['learning_rate'])
        optimizer_ids=[id(v) for g in optimizer.param_groups for v in g['params']]
        assert set(optimizer_ids)=={id(v) for v in model.parameters()} and len(optimizer_ids)==len(set(optimizer_ids))
        scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=cfg['train']['max_epochs'],eta_min=cfg['train']['minimum_learning_rate'])
        sources={str(p.relative_to(ROOT)):sha256(p) for d in ['src','scripts'] for p in (ROOT/d).glob('*.py')}
        training_sources={k:v for k,v in sources.items() if k.startswith('src/') or k=='scripts/train_base_r1.py'}
        env=environment(device);scale=train.meta['scales']['amplitude_divisor'];devloader=loader(dev,cfg)
        start_epoch=0;best=float('inf');best_epoch=0;bad=0;elapsed_total=0.0
        if args.resume:
            state=torch.load(out/'last.pth',map_location='cpu',weights_only=True)
            if state['config_hash']!=object_hash(cfg) or state['cache_hash']!=cache_hash or state['source_hashes']!=training_sources:
                raise RuntimeError('Resume provenance mismatch; original run preserved')
            model.load_state_dict(state['model_state_dict']);optimizer.load_state_dict(state['optimizer_state_dict']);scheduler.load_state_dict(state['scheduler_state_dict'])
            torch.set_rng_state(state['torch_rng_state'])
            start_epoch=state['epoch'];best=state['best'];best_epoch=state['best_epoch'];bad=state['bad_epochs'];elapsed_total=state['elapsed_seconds']
            records=[json.loads(s) for s in (out/'history.jsonl').read_text().splitlines()] if (out/'history.jsonl').exists() else []
            records=[r for r in records if r['epoch']<start_epoch]+[state['last_event']]
            (out/'history.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
        else:
            write_json(out/'environment.json',env);write_json(out/'config.json',cfg);write_json(out/'source_hashes.json',sources)
            write_json(out/'model_structure.json',model.verify_structure())
            write_json(out/'provenance.json',{'initial_sha256':initial_hash,'cache_manifest_sha256':cache_hash,'gate_sha256':sha256(gate_path),
                'source_hashes':sources,'input_multiplier':gain,'original_base_read_only':True})
            ma,mp=mean_predictor(train);np.savez(out/'training_mean_predictor.npz',amplitude=ma,phase=mp)
            write_json(out/'mean_baseline_dev.json',evaluate_mean(ma,mp,devloader,scale))
            write_json(out/'initial_dev.json',evaluate(predictor,devloader,device,scale))
            rng=np.random.default_rng(cfg['pairing_seed']);order=rng.permutation(len(dev));permutation=np.empty(len(dev),dtype=np.int64)
            permutation[order]=np.roll(order,1);assert np.all(permutation!=np.arange(len(dev)))
            np.save(out/'dev_reference_permutation.npy',permutation)
        counter={'steps':0}
        handle=optimizer.register_step_post_hook(lambda *args:counter.__setitem__('steps',counter['steps']+1))
        stop_reason='maximum_epochs'
        for epoch in range(start_epoch,cfg['train']['max_epochs']):
            if bad>=cfg['train']['early_stopping_patience']:stop_reason='early_stopping';break
            synchronize(device);t=time.perf_counter();lr=optimizer.param_groups[0]['lr'];counter['steps']=0
            generator=torch.Generator().manual_seed(cfg['seed']+epoch)
            tr=training_epoch(predictor,loader(train,cfg,True,generator),device,optimizer,cfg['train'])
            tr['optimizer_steps']=counter['steps'];tr['expected_batches']=len(loader(train,cfg))
            assert tr['samples']==4096 and tr['optimizer_steps']==128
            dv=evaluate(predictor,devloader,device,scale);synchronize(device)
            seconds=time.perf_counter()-t;elapsed_total+=seconds;score=dv[cfg['train']['selection_metric']]
            improved=score<best-cfg['train']['selection_min_delta']
            if improved:
                best=score;best_epoch=epoch+1;bad=0
                atomic_torch_save(cpu_state_dict(model),out/'best_state_dict.pth')
                write_json(out/'best_metadata.json',{'epoch':best_epoch,'selection_metric':cfg['train']['selection_metric'],'dev_metrics':dv,
                    'config':cfg,'cache_manifest_sha256':cache_hash,'source_sha256':sources,'checkpoint_sha256':sha256(out/'best_state_dict.pth'),
                    'environment':env,'initial_sha256':initial_hash,'source':'own fresh base training; input policy required; diagnostic fitted weights not used'})
            else:bad+=1
            scheduler.step()
            event={'epoch':epoch+1,'learning_rate':lr,'train':tr,'dev':dv,'epoch_seconds':seconds,'cumulative_epoch_seconds':elapsed_total,
                   'best_epoch':best_epoch,'saved_best':improved,'bad_epochs':bad}
            state={'model_state_dict':cpu_state_dict(model),'optimizer_state_dict':optimizer.state_dict(),'scheduler_state_dict':scheduler.state_dict(),
                   'torch_rng_state':torch.get_rng_state(),'epoch':epoch+1,'best':best,'best_epoch':best_epoch,'bad_epochs':bad,'elapsed_seconds':elapsed_total,
                   'config_hash':object_hash(cfg),'cache_hash':cache_hash,'source_hashes':training_sources,'last_event':event}
            atomic_torch_save(state,out/'last.pth');append_event(out/'history.jsonl',event)
        handle.remove()
        history=[json.loads(s) for s in (out/'history.jsonl').read_text().splitlines()]
        write_json(out/'summary.json',{'epochs':len(history),'best_epoch':best_epoch,'epoch_seconds_total':elapsed_total,'stop_reason':stop_reason,
            'training_samples':len(train),'development_samples':len(dev),'total_optimizer_steps':sum(r['train']['optimizer_steps'] for r in history),
            'checkpoint_reload_pending':True,'final_test_accessed':False})
    except BaseException:
        with (out/'failures.jsonl').open('a') as f:f.write(json.dumps({'traceback':traceback.format_exc()})+'\n')
        raise

if __name__=='__main__':main()
