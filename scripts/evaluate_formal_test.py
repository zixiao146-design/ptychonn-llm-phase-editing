"""Single sealed final evaluation phase; no proposal generation or selection."""
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from skimage.transform import resize
from src.formal import OUT,RUNS,context,verify_lock,all_complete,event
from src.common import ROOT,write_json,sha256,select_device,environment
from src.edit_data import region_ids,poisson_inputs
from src.edit_pilot import read_json,load_core,full_predict,metric_arrays
from src.edit_space import PhaseEditor,TARGET,tensor_digest


def verify_seal():
    verify_lock();seal=read_json(OUT/'selected_seal.json')
    assert all_complete(['llm','random','adam'])
    assert seal['protocol_sha256']==sha256(OUT/'locked_protocol.json')
    for name,h in seal['files'].items():
        if sha256(ROOT/name)!=h:raise RuntimeError('Selected model/config changed after seal: '+name)
    return seal


def prepare_test(cfg,base,meta):
    path=OUT/'test/data'
    if (path/'manifest.json').exists():
        info=read_json(path/'manifest.json')
        for k,h in info['array_sha256'].items():assert sha256(path/(k+'.npy'))==h
        return
    path.mkdir(parents=True,exist_ok=True);start=time.perf_counter()
    ids=region_ids(cfg['final_test']['region']);assert len(ids)==1521
    raw=np.load(ROOT/'data/cache/raw_diff_arr_0.npy',mmap_mode='r',allow_pickle=False)
    ref=np.load(ROOT/'data/raw/20191008_39_amp_pha_10nm_full.npy',mmap_mode='r',allow_pickle=False)
    assert raw.shape==(161,161,256,256) and ref.shape==(161,161,64,64)
    shape=(1521,1,64,64);x=np.empty(shape,np.float32);a=np.empty_like(x);p=np.empty_like(x)
    gain=meta['scales']['input_divisor'];scale=meta['scales']['amplitude_divisor']
    for i,sid in enumerate(ids):
        r,c=divmod(int(sid),161);im=np.asarray(raw[r,c]);z=np.asarray(ref[r,c])
        assert 122<=r<161 and 122<=c<161
        if (im<0).any() or not np.isfinite(im).all() or not np.isfinite(z).all():raise FloatingPointError('Invalid test data')
        reduced=resize(im[32:-32,32:-32],(64,64),preserve_range=True,anti_aliasing=True).astype(np.float32);reduced[reduced<3]=0
        x[i,0]=reduced/gain;a[i,0]=np.abs(z)/scale;p[i,0]=np.angle(z)
    noise_cfg=json.loads(json.dumps(cfg));noise_cfg['noise']['seed']=cfg['final_test']['noise_seed']
    noisy=poisson_inputs(x,ids,.01,noise_cfg,gain)
    arrays={'sample_ids':ids,'clean':x,'noisy':noisy,'amplitude':a,'phase':p}
    for k,v in arrays.items():np.save(path/(k+'.npy'),v)
    (path/'samples.csv').write_text('order,sample_id,scan_row,scan_col\n'+''.join(f'{i},{int(s)},{int(s)//161},{int(s)%161}\n' for i,s in enumerate(ids)))
    write_json(path/'manifest.json',{'array_sha256':{k:sha256(path/(k+'.npy')) for k in arrays},
        'shape':list(shape),'samples':1521,'region':cfg['final_test']['region'],'noise':noise_cfg['noise'],
        'fixed_figure_rows':cfg['final_test']['figure_rows'],'fixed_figure_sample_ids':ids[cfg['final_test']['figure_rows']].tolist(),
        'scales':meta['scales'],'sources':meta['sources'],'preprocessing_version':meta['preprocessing_version'],
        'preprocessing':'same crop32 -> antialias preserve_range resize64 -> FP32 -> threshold3 -> fixed divisor; wrapper restores once',
        'implementation_sha256':sha256(Path(__file__)),'seconds':time.perf_counter()-start,'reference':'ePIE reference reconstruction',
        'noise_generated_once_for_all_models':True})


def main():
    started=time.perf_counter();seal=verify_seal();cfg,_,base,meta=context('R1');target=OUT/'test'
    if (target/'results.json').exists():
        print('Final unified test already complete; no additional evaluation.');return
    if not (target/'opened.json').exists():
        write_json(target/'opened.json',{'opened_unix':time.time(),'selected_seal_sha256':sha256(OUT/'selected_seal.json'),
            'protocol_sha256':sha256(OUT/'locked_protocol.json'),'conditions_satisfied':True,
            'authorization':'2026-11-18 user request: automatic test after all candidates, selections, seals and fixed protocol',
            'configuration':cfg['final_test']})
        event('final_test_opened',test_samples=1521,conditions=['clean','noisy'])
    else:event('final_test_phase_resumed_same_sealed_models')
    prepare_test(cfg,base,meta);device=select_device(cfg['device']);folder=target/'data'
    arrays={k:np.load(folder/(k+'.npy'),mmap_mode='r',allow_pickle=False) for k in ['clean','noisy','amplitude','phase','sample_ids']}
    fig=cfg['final_test']['figure_rows'];scale=meta['scales']['amplitude_divisor'];gain=meta['scales']['input_divisor']
    models={'frozen':OUT/'R1/selected/frozen/state_dict.pth'}
    models.update({r+'_'+m:OUT/r/'selected'/m/'state_dict.pth' for r in RUNS for m in ['llm','random','adam']})
    base_editor=PhaseEditor(load_core(cfg,device));results={};target.joinpath('models').mkdir(exist_ok=True)
    for label,checkpoint in models.items():
        output=target/'models'/label
        if (output/'metrics.json').exists():results[label]=read_json(output/'metrics.json');continue
        output.mkdir(exist_ok=True);info=read_json(checkpoint.parent/'inference.json');assert sha256(checkpoint)==info['checkpoint_sha256']
        model=load_core(cfg,device,checkpoint);state=model.state_dict()
        expected=base_editor.base_weight()*torch.tensor(info['effect']['coefficients'],dtype=torch.float32).repeat_interleave(8).reshape(1,64,1,1)
        assert torch.equal(expected,state[TARGET].cpu())
        assert all(tensor_digest(v)==base_editor.base_digests[k] for k,v in state.items() if k!=TARGET)
        result={'checkpoint':str(checkpoint.relative_to(ROOT)),'checkpoint_sha256':sha256(checkpoint),'coefficients':info['effect']['coefficients'],'conditions':{}}
        for condition in ['clean','noisy']:
            pa,pp,seconds=full_predict(model,arrays[condition],gain,cfg['batch_size'])
            metrics=metric_arrays(pa,pp,arrays['amplitude'],arrays['phase'],scale)
            if not all(np.isfinite(v) for v in metrics.values() if isinstance(v,(int,float))):raise FloatingPointError('Nonfinite final metric')
            frozen_path=target/(condition+'_frozen_amplitude.npy')
            if label=='frozen':np.save(frozen_path,pa)
            amplitude_delta=float(np.max(np.abs(pa-np.load(frozen_path,mmap_mode='r',allow_pickle=False))))
            assert amplitude_delta<=cfg['tolerance']['amplitude_max_abs_scaled']
            result['conditions'][condition]={'metrics':metrics,'full_forward_seconds':seconds,'sample_presentations':1521,'amplitude_max_abs_vs_frozen':amplitude_delta}
            np.savez_compressed(output/(condition+'_figures.npz'),amplitude=pa[fig],phase=pp[fig],sample_ids=arrays['sample_ids'][fig])
        write_json(output/'metrics.json',result);results[label]=result
        event('final_model_evaluated',model=label)
    verify_seal()
    report={'models':results,'frozen_reuse':{r:'frozen' for r in RUNS},'unique_models':10,'logical_models':12,
        'all_samples':1521,'final_test_seed':2026111899,'full_forward_seconds':sum(v['full_forward_seconds'] for r in results.values() for v in r['conditions'].values()),
        'full_forward_sample_presentations':1521*2*10,'seconds_this_invocation':time.perf_counter()-started,'environment':environment(device),
        'completed_unix':time.time(),'no_reselection':True,'same_test_inputs_for_all':True,'selected_seal_sha256':sha256(OUT/'selected_seal.json')}
    write_json(target/'results.json',report);event('final_test_completed',unique_models=10)
    print(json.dumps({'complete':True,'unique_models':10,'samples':1521,'seconds':report['seconds_this_invocation']}))

if __name__=='__main__':main()
