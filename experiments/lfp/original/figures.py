"""Optical evidence panels made from frozen numeric records."""
import csv
import os
import sys
from pathlib import Path

import numpy as np
from .common import OUT,BASES,ORIG,read,save,table
from . import optics,structure
from .delivery import key_for

FIG=OUT/'figures'
COL={'Reference':'#202a35','zero':'#939ba6','calib2':'#ac8653','Adam':'#007983','rule':'#d98b21','M0':'#7666ac','M2':'#bd4351'}
LABEL={'zero':'Frozen','calib2':'2-param.','Adam':'Adam','rule':'Rule','M0':'M0','M2':'M2','Reference':'LSQML'}
def pyplots():
    os.environ.setdefault('MPLCONFIGDIR',str(OUT/'plot_cache'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Helvetica','DejaVu Sans'],
        'font.size':8,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none',
        'legend.frameon':False,'axes.linewidth':.65,'savefig.dpi':300,'lines.linewidth':1.1})
    FIG.mkdir(parents=True,exist_ok=True)
    return plt


def export(fig,axes,name):
    code=Path.home()/'.codex/skills/nature-figure/scripts'
    if (code/'audit_panel_alignment.py').exists():
        sys.path.insert(0,str(code))
        from audit_panel_alignment import require_matplotlib_panel_alignment
        require_matplotlib_panel_alignment(fig,axes=list(np.asarray(axes).flat),json_out=FIG/(name+'_layout.json'),strict=True)
    else:
        fig.canvas.draw()
        layout=[ax.get_position().bounds for ax in np.asarray(axes).flat]
        save(FIG/(name+'_layout.json'),dict(figure_fraction_bounds=layout))
    fig.savefig(FIG/(name+'.pdf'))
    fig.savefig(FIG/(name+'.svg'))
    fig.savefig(FIG/(name+'.png'),dpi=300)


def closure_plot():
    plt=pyplots()
    with np.load(OUT/'optics/calibration_arrays.npz') as f:
        obs=optics.shape(f['observed']);sim=optics.shape(f['predicted']);d=f['normalized_residual'];ids=f['ids']
    lim=max(float(obs.max()),float(sim.max()))
    err=float(abs(d).max())
    fig,ax=plt.subplots(2,3,figsize=(7.0,4.45))
    fig.subplots_adjust(left=.10,right=.83,top=.88,bottom=.08,wspace=.20,hspace=.24)
    for j,i in enumerate([0,4]):
        for k,z in enumerate((obs,sim,d)):
            a=ax[j,k]
            im=a.imshow(z[i],cmap='RdBu_r' if k==2 else 'viridis',vmin=-err if k==2 else 0,vmax=err if k==2 else lim,interpolation='nearest')
            a.set_xticks([0,32,63]);a.set_yticks([0,32,63] if k==0 else [])
            if k==0:a.set_ylabel(f"F{j+1} · frame {ids[i]}\ndetector pixel")
            if j==0:a.set_title(['CCD observation','LSQML + probe','Prediction − observation'][k],fontsize=9)
            if k==0 and j==0:ipos=im
            if k==2 and j==0:ineg=im
    for pos,im,title in [([.87,.56,.014,.25],ipos,'Intensity fraction'),([.87,.15,.014,.25],ineg,'Signed difference')]:
        cax=fig.add_axes(pos);bar=fig.colorbar(im,cax=cax);bar.formatter.set_powerlimits((0,0));bar.update_ticks();bar.set_label(title)
    export(fig,ax,'01_reference_closure');plt.close(fig)


def network_diffraction(seal):
    plt=pyplots()
    with np.load(OUT/'evaluation/reference_diffraction.npz') as a:
        obs=optics.shape(a['measured_cases']);ref=optics.shape(a['reference_cases']);ids=a['case_ids']
    rows=[];source={'ids':ids,'measured':obs,'LSQML':ref}
    for b in BASES:
        rec=next(r for r in seal['rows'] if r['base']==b and r['name']=='Adam')
        with np.load(OUT/'evaluation'/b/(key_for(rec)+'_cases.npz')) as f:
            phase=np.exp(1j*f['prediction'].astype('f8'))
            probe=np.load(OUT/'optics/probe.npy')
            full=optics.shape(optics.intensity(f['amplitude_pred']*phase,probe))
            cond=optics.shape(optics.intensity(f['amplitude_ref']*phase,probe))
        source[b+'_model']=full;source[b+'_conditioned']=cond
        rows.append([obs[0],ref[0],full[0],full[0]-obs[0],cond[0]-obs[0]])
    from .common import npz
    npz(FIG/'network_diffraction.npz',**source)
    vmax=max(np.max(planes[:3]) for planes in rows)
    lim=max(np.max(np.abs(planes[3:])) for planes in rows)
    fig,axs=plt.subplots(2,5,figsize=(9.4,3.9))
    fig.subplots_adjust(left=.075,right=.87,top=.87,bottom=.09,wspace=.17,hspace=.18)
    for j,planes in enumerate(rows):
        for k,(ax,z) in enumerate(zip(axs[j],planes)):
            im=ax.imshow(z,interpolation='nearest',cmap='viridis' if k<3 else 'RdBu_r',vmin=0 if k<3 else -lim,vmax=vmax if k<3 else lim)
            ax.set_xticks([]);ax.set_yticks([])
            if k==0:ax.set_ylabel(BASES[j])
            if j==0:ax.set_title(['Observation','LSQML','Adam','Full residual','Ref. amp. residual'][k],fontsize=8)
            if j==0 and k==0:raw_im=im
            if j==0 and k==3:diff_im=im
    for pos,im,label in [([.90,.58,.012,.22],raw_im,'Intensity fraction'),([.90,.16,.012,.22],diff_im,'Signed difference')]:
        bar=fig.colorbar(im,cax=fig.add_axes(pos));bar.formatter.set_powerlimits((0,0));bar.update_ticks();bar.set_label(label,fontsize=8)
    fig.suptitle(f'LFP frame {ids[0]} · measured and predicted diffraction',y=.985,fontsize=10)
    export(fig,axs,'01b_network_diffraction');plt.close(fig)


def recovery_plot(prefixes):
    plt=pyplots()
    fig,axs=plt.subplots(1,2,figsize=(7.9,3.2),sharex=True,sharey=True)
    fig.subplots_adjust(left=.09,right=.98,top=.88,bottom=.22,wspace=.14)
    for ax,b in zip(axs,BASES):
        for name,label,col in [('u89','89 coefficients','#778da5'),('phase','Phase decoder','#007983')]:
            vals=[r for r in prefixes if r['space']==name and r['base']==b]
            x=[r['mean_contrast_error'] for r in vals];y=[r['mean_profile'] for r in vals]
            ax.scatter(x,y,color=col,s=9,alpha=.6,label=label)
            win=[r for r in vals if r['gate_pass']]
            ax.scatter([r['mean_contrast_error'] for r in win],[r['mean_profile'] for r in win],s=18,facecolors='none',edgecolors='#172b36',linewidths=.6,label='Passes both regions' if name=='phase' else None)
        ax.set_title(b);ax.set_xlabel('Local contrast error (rad)');ax.grid(alpha=.13)
    axs[0].set_ylabel('Relative-profile error (rad)')
    fig.legend(*axs[0].get_legend_handles_labels(),loc='lower center',ncol=3,bbox_to_anchor=(.5,-.01))
    export(fig,axs,'02_recovery');plt.close(fig)


def fixed_cases(seal):
    plt=pyplots();profiles=[];manifest={}
    post={r['id']:r for r in seal['rows']}
    methods=['Reference','zero','calib2','Adam','rule','M0','M2']
    for b in BASES:
        sets={}
        for tag in methods[1:]:
            name=tag+('_1' if tag in ('M0','M2') else '')
            path=OUT/'evaluation'/b/(key_for(post[b+'/'+name])+'_cases.npz')
            with np.load(path) as f:
                sets[tag]=f['prediction']
                if tag=='zero':
                    ids=f['ids'];sets['Reference']=f['reference'];lines=f['lines'];good=f['valid']
            manifest[b+'/'+name]=str(path.relative_to(OUT))
        fig,axs=plt.subplots(3,len(methods),figsize=(10.35,4.54))
        fig.subplots_adjust(left=.077,right=.92,top=.88,bottom=.06,wspace=.12,hspace=.13)
        for j,fid in enumerate(ids):
            for k,name in enumerate(methods):
                ax=axs[j,k];im=ax.imshow(sets[name][j],cmap='twilight_shifted',vmin=-np.pi,vmax=np.pi,interpolation='nearest')
                if j==0:ax.set_title(LABEL[name]+(' · r1' if name in ('M0','M2') else ''),fontsize=9)
                ax.set_xticks([]);ax.set_yticks([])
                if k==0:ax.set_ylabel(f'Frame {fid}')
                if k==0:
                    for role,line in enumerate(lines[j]):
                        if good[j,role]:ax.plot(line%64,line//64,c=['white','#f3bd49'][role],lw=.75)
        fig.suptitle(f'{b} · LFP retrospective query · fixed frames',y=.98,fontsize=11)
        bar=fig.colorbar(im,cax=fig.add_axes([.94,.21,.012,.50]));bar.set_ticks([-np.pi,0,np.pi],labels=['−π','0','π']);bar.set_label('Phase (rad)')
        export(fig,axs,'03_phases_'+b);plt.close(fig)
        fig,axs=plt.subplots(3,3,figsize=(9.2,6.15),sharex='col',sharey='col')
        fig.subplots_adjust(left=.092,right=.98,top=.91,bottom=.14,wspace=.19,hspace=.24)
        for j,fid in enumerate(ids):
            for k,label in enumerate(('Interface','Local variation','Native row 32')):
                ax=axs[j,k]
                for name in ('Reference','zero','Adam','rule','M0','M2'):
                    p=sets[name][j]
                    if k<2:
                        u=p.ravel()[lines[j,k]]
                        value=structure.wrap(u-structure.cm(u[None,structure.LEFT])[0]);x=structure.OFF
                        if not good[j,k]:continue
                    else:x=np.arange(64);value=p[32]
                    ax.plot(x,value,c=COL[name],lw=1.6 if name=='Reference' else 1.05,
                        ls={'Reference':'-','zero':':','Adam':'-','rule':'--','M0':'-.','M2':'-' }[name],label=LABEL[name],alpha=.9)
                    profiles.extend(dict(base=b,frame=int(fid),kind=label,method=name,x=int(i),phase_rad=float(v)) for i,v in zip(x,value))
                if j==0:ax.set_title(label)
                if k==0:ax.set_ylabel(f'Frame {fid}\nPhase (rad)')
                if j==2:ax.set_xlabel('Offset (px)' if k<2 else 'Column (px)')
                ax.grid(alpha=.15)
        fig.legend(*axs[0,0].get_legend_handles_labels(),loc='lower center',ncol=6)
        export(fig,axs,'04_profiles_'+b);plt.close(fig)
    table(FIG/'fixed_profiles.csv',profiles);return manifest


def trajectory_plot(pairs,costrows):
    plt=pyplots()
    fig,axs=plt.subplots(1,3,figsize=(9.4,3.45))
    fig.subplots_adjust(left=.09,right=.985,top=.88,bottom=.25,wspace=.40)
    for k,(field,title) in enumerate([('E_profile','Profile error (rad)'),('E_contrast','Contrast error (rad)'),('predicted_amp_TV','Diffraction shape TV')]):
        a=axs[k]
        for j,b in enumerate(BASES):
            v=[r for r in pairs if r['base']==b]
            a.scatter(np.arange(len(v))+.15*j,[r['delta_'+field] for r in v],s=29,color=('#447893','#c07344')[j],marker=('o','s')[j],label=b)
        a.axhline(0,color='#5e6772',lw=.7);a.set_title(title);a.set_xlabel('Trajectory pair');a.set_xticks([.075,1.075,2.075],['1','2','3']);a.margins(x=.2)
    axs[0].set_ylabel('M2 − M0');fig.legend(*axs[0].get_legend_handles_labels(),loc='lower center',ncol=2)
    export(fig,axs,'05_memory_pairs');plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(7.7,3.45),sharey=True)
    fig.subplots_adjust(left=.11,right=.975,top=.88,bottom=.26,wspace=.15)
    for b,ax in zip(BASES,axs):
        for method in ('rule','M0','M2','Adam'):
            for t in [x for x in costrows if x['base']==b and x['method']==method]:
                track=t['id']
                if method=='Adam':
                    rec=read(OUT/'recovery/decision.json')['results']['phase'][b]['winner']
                    rows=[read(p) for p in sorted((OUT/'recovery/phase'/b/str(rec['lr'])).glob('step_*.json'))]
                else:rows=[read(p) for p in sorted((OUT/'main/tracks'/b/track).glob('turn_*.json'))]
                xx=[];yy=[];best=rows[0]['gate']['mean_profile']
                for rr in rows:
                    if rr['gate']['passes']:best=min(best,rr['gate']['mean_profile'])
                    xx.append(rr['step']);yy.append(best)
                ax.step(xx,yy,where='post',color=COL[method],alpha=.67,label=LABEL[method] if t.get('rep') in (None,1) else None)
        ax.set_title(b);ax.set_xlabel('Numerical updates spent');ax.grid(alpha=.14);ax.set_xlim(-2,122)
    axs[0].set_ylabel('Best eligible profile error (rad)')
    fig.legend(*axs[0].get_legend_handles_labels(),loc='lower center',ncol=4)
    export(fig,axs,'06_budget');plt.close(fig)


def build_figures(seal,prefixes,pairs,trials):
    closure_plot();recovery_plot(prefixes)
    cases=fixed_cases(seal)
    network_diffraction(seal)
    trajectory_plot(pairs,trials)
    save(FIG/'sources.json',dict(closure='optics/calibration_arrays.npz; first preregistered position per support region',
        network_diffraction='figures/network_diffraction.npz; fixed first query frame, selected Adam on each base; residual = prediction minus observation',recovery='tables/recovery_prefixes.csv',phase_and_profile_inputs=cases,phase_limits_rad=[-np.pi,np.pi],
        display='all 3 preregistered historical frame offsets; same first trajectory label for both LLM methods and both bases; all 6 pairs shown separately',
        profiles='figures/fixed_profiles.csv',paired='tables/memory_pairs.csv',costs='tables/trajectory_cost.csv; raw turn and step files'))
