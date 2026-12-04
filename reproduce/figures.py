"""Reconstruct the numerical panels behind course figures 1–4 on predeclared frames."""
import argparse
from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from reproduce.forward import ROOT, get_json, infer, read_arrays, read_state, state_uid
from reproduce.tables import BASES, read_csv
from src.lfp import propagation, structure
from src.model import PtychoNN


def export(fig, folder, name):
    fig.savefig(folder/(name+'.png'),dpi=175,facecolor='white')
    plt.close(fig)


def panels(ax, values, names, cmap, low, high):
    for cell, image, name in zip(ax, values, names):
        cell.imshow(image,cmap=cmap,vmin=low,vmax=high,interpolation='nearest')
        cell.set_title(name,fontsize=9)
        cell.set_xticks([]); cell.set_yticks([])


def formal(out, device):
    folder=ROOT/'assets/formal'
    cfg=get_json(folder/'inference.json')
    data=read_arrays(folder/'test.npz')
    idx=int(np.flatnonzero(data['sample_ids']==122*161+122).item())
    x=data['clean'][idx:idx+1]
    network=PtychoNN().to(device)
    network.load_state_dict(read_state(folder/'base.pth',cfg['base_sha256']))
    amp,phase=infer(network,x,cfg['input_multiplier'],device)
    fig,ax=plt.subplots(1,3,figsize=(8,2.8),layout='constrained')
    panels(ax[:1],[np.log1p(x[0,0]*cfg['input_multiplier'])],['log(1 + intensity)'],'magma',0,None)
    panels(ax[1:2],[amp[0,0]*cfg['amplitude_scale']],['Amplitude (a.u.)'],'gray',0,cfg['amplitude_scale'])
    panels(ax[2:],[phase[0,0]],['Phase (rad)'],'twilight_shifted',-np.pi,np.pi)
    fig.suptitle('Frozen PtychoNN · clean scan (122, 122)')
    export(fig,out,'figure1')
    rows=read_csv(ROOT/'evidence/formal/final_test_raw.csv')
    fig,ax=plt.subplots(1,2,figsize=(8,3),layout='constrained')
    methods=['random','adam','llm']
    for a,condition in zip(ax,('noisy','clean')):
        scores={(r['run_id'],r['method']):float(r['phase_one_minus_cos']) for r in rows if r['condition']==condition}
        a.axhline(scores['shared_once','frozen'],ls='--',color='grey',label='Frozen')
        for run in ('R1','R2','R3'):
            a.plot(methods,[scores[run,m] for m in methods],marker='o',label=run)
        a.set_title(condition);a.set_ylabel('Phase objective J');a.legend(fontsize=7)
    export(fig,out,'figure2')


def optical(out, device):
    folder=ROOT/'assets/lfp'
    spec=get_json(folder/'inference.json')
    query=read_arrays(folder/'query.npz')
    i=int(np.flatnonzero(query['ids']==2559).item())
    # Preserve the historical batch size for each model.
    x=query['x'][:32,None]
    if i>=len(x): raise ValueError('Fixed frame moved')
    z=query['z'][i]
    probe=np.load(folder/'probe.npy',allow_pickle=False)
    predicted={}
    for base in BASES:
        cfg=spec[base]
        initial=read_state(folder/cfg['file'],cfg['sha256'])
        for name in (('zero','Adam','rule','M0_1','M2_1') if base==BASES[0] else ('Adam',)):
            sel=cfg['selected'][name]
            state=dict(initial)
            if sel.get('head_file'):
                state.update({k:torch.from_numpy(v) for k,v in read_arrays(folder/sel['head_file']).items()})
            if state_uid(state)!=sel['uid']: raise ValueError('Seal mismatch')
            network=PtychoNN().to(device)
            network.load_state_dict(state)
            a,p=infer(network,x,cfg['multiplier'],device)
            predicted[base,name]=(a[i,0]*cfg['amplitude_scale'],p[i,0])
    ref=np.angle(z)
    methods=['zero','Adam','rule','M0_1','M2_1']
    fig,ax=plt.subplots(1,6,figsize=(11,2.5),layout='constrained')
    panels(ax,[ref]+[predicted[BASES[0],m][1] for m in methods],['LSQML']+methods,'twilight_shifted',-np.pi,np.pi)
    lines=structure.locations(ref[None])['lines'][0]
    for line,color in zip(lines,('white','gold')):
        ax[0].plot(line%64,line//64,c=color,linewidth=1)
    fig.suptitle('LFP frame 2559 · B_new1 · phase limits [−π, π] rad')
    export(fig,out,'figure3')
    obs=propagation.shape(query['x'][i])
    lsq=propagation.shape(propagation.intensity(z,probe))
    planes=[]
    for base in BASES:
        a,p=predicted[base,'Adam']
        phasor=np.exp(1j*p.astype('f8'))
        sim=propagation.shape(propagation.intensity(a*phasor,probe))
        fixed=propagation.shape(propagation.intensity(np.abs(z)*phasor,probe))
        planes.append([obs,lsq,sim,sim-obs,fixed-obs])
    vmax=max(float(im.max()) for row in planes for im in row[:3])
    limit=max(float(np.abs(im).max()) for row in planes for im in row[3:])
    fig,ax=plt.subplots(2,5,figsize=(10,4.5),layout='constrained')
    for i,row in enumerate(planes):
        panels(ax[i,:3],row[:3],['Observation','LSQML','Adam'],'viridis',0,vmax)
        panels(ax[i,3:],row[3:],['Full residual','Reference amp. residual'],'RdBu_r',-limit,limit)
        ax[i,0].set_ylabel(BASES[i])
    fig.colorbar(ax[0,0].images[0],ax=ax[:,:3].ravel().tolist(),shrink=.68,label='Intensity fraction')
    fig.colorbar(ax[0,3].images[0],ax=ax[:,3:].ravel().tolist(),shrink=.68,label='Predicted − observed')
    fig.suptitle('LFP frame 2559 · normalized detector intensity')
    export(fig,out,'figure4')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=Path('output/figures'))
    parser.add_argument('--device',choices=('cpu','mps'),default='cpu')
    args=parser.parse_args()
    if args.device=='cpu':torch.set_num_threads(min(4,torch.get_num_threads()))
    if args.device=='mps' and not torch.backends.mps.is_available():parser.error('MPS unavailable')
    args.out.mkdir(parents=True,exist_ok=True)
    formal(args.out,args.device)
    optical(args.out,args.device)
    print('figure1.png … figure4.png',args.out)
