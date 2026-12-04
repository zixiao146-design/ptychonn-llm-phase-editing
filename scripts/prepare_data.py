"""Inspect headers, make spatial split first, then stream FP32 train/dev caches."""
import argparse
import csv
import itertools
import json
import math
from pathlib import Path
import shutil
import sys
import zipfile
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import ROOT, read_config, write_json, sha256, object_hash
import numpy as np
from numpy.lib import format as npfmt
from skimage.transform import resize

VERSION = 'base_preprocess_v1'

def header(stream):
    version = npfmt.read_magic(stream)
    if version == (1, 0): shape, order, dtype = npfmt.read_array_header_1_0(stream)
    elif version == (2, 0): shape, order, dtype = npfmt.read_array_header_2_0(stream)
    else: raise ValueError(f'Unsupported NPY header {version}')
    return {'shape': list(shape), 'fortran_order': order, 'dtype': str(dtype),
            'array_bytes': int(math.prod(shape)*dtype.itemsize), 'header_bytes': stream.tell()}

def make_split(cfg, out):
    rows, cols = cfg['data']['scan_shape']
    stop, start = cfg['split']['train_stop'], cfg['split']['other_start']
    regions = {'train': (0,stop,0,stop), 'dev': (0,stop,start,cols),
               'adapt': (start,rows,0,stop), 'test': (start,rows,start,cols)}
    membership = np.zeros((rows,cols), dtype=np.uint8)
    ids = {}
    for i,(name,(r0,r1,c0,c1)) in enumerate(regions.items(),1):
        membership[r0:r1,c0:c1] = i
        ids[name] = np.flatnonzero(membership.ravel()==i)
    selected = {}
    for name, offset in [('train',0),('dev',1)]:
        rng = np.random.default_rng(cfg['seed']+offset)
        selected[name] = np.sort(rng.choice(ids[name], size=cfg['split'][name+'_samples'], replace=False))
        np.save(out/f'{name}_indices.npy', selected[name])
    rng = np.random.default_rng(cfg['seed']+2)
    diagnostic_rows = sorted(rng.choice(len(selected['train']), cfg['split']['diagnostic_samples'], replace=False).tolist())
    rng = np.random.default_rng(cfg['seed']+3)
    figure_rows = sorted(rng.choice(len(selected['dev']), cfg['split']['figure_samples'], replace=False).tolist())
    active = set(np.concatenate(list(selected.values())).tolist())
    labels = ['excluded_gap','train','dev','adapt','test']
    with (out/'split.csv').open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['sample_id','scan_row','scan_col','region','used_in_stage1','nominal_row_nm','nominal_col_nm'])
        for r,c in np.ndindex(rows,cols):
            sid = r*cols+c
            writer.writerow([sid,r,c,labels[membership[r,c]],int(sid in active),r*30,c*30])
    checks=[]
    for (a,ra),(b,rb) in itertools.combinations(regions.items(),2):
        distances=[]
        for k in [0,2]:
            lo1,hi1,lo2,hi2=ra[k],ra[k+1]-1,rb[k],rb[k+1]-1
            distances.append(max(0,lo2-hi1,lo1-hi2))
        separation = np.asarray(distances)*cfg['split']['scan_step_nm']
        overlaps = bool(np.all(separation < cfg['split']['reference_fov_nm']))
        if overlaps: raise RuntimeError(f'Reference rectangles overlap between {a} and {b}')
        checks.append({'sets':[a,b], 'minimum_axis_separation_steps':distances,
                       'minimum_axis_separation_nm':separation.tolist(), 'overlapping_reference_windows':0})
    result={'regions_half_open':regions, 'counts':{labels[i]:int((membership==i).sum()) for i in range(5)},
            'used_counts':{k:len(v) for k,v in selected.items()},
            'window_geometry':cfg['split'], 'pairwise_rectangular_overlap_check':checks,
            'minimum_separating_center_distance_nm':(start-stop+1)*cfg['split']['scan_step_nm'],
            'gap_rows_and_columns_half_open':[stop,start],
            'scope':'Same specimen and ePIE reconstruction; geometric non-overlap is conditional on published regular-grid geometry, not statistical independence.',
            'reference_test_pixels_accessed':False}
    write_json(out/'split_manifest.json',result)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    colors=['#e5e7eb','#2364aa','#f0a202','#46a187','#88498f']
    fig,ax=plt.subplots(figsize=(7.3,6.3),constrained_layout=True)
    ax.imshow(membership,cmap=ListedColormap(colors),vmin=0,vmax=4,interpolation='nearest')
    ax.set(xlabel='Scan column (nominal step 30 nm)',ylabel='Scan row (nominal step 30 nm)',
           title='Spatial partition: 22 excluded rows / columns\nNearest cross-set centers: 690 nm; reference window: 640 nm')
    ax.legend(handles=[Patch(color=colors[i],label=f'{labels[i]}: {result["counts"][labels[i]]}') for i in range(5)],loc='upper left',bbox_to_anchor=(1,1))
    fig.savefig(out/'spatial_split.png',dpi=160);plt.close(fig)
    return ids,selected,diagnostic_rows,figure_rows

def geometry_check(ref):
    """Use only train-region labels. Test axis, sign and shifts 1..5 without fitting pixels."""
    evidence=[]
    for scan_axis in [0,1]:
        candidates=[]
        for image_axis in [0,1]:
            for shift in [-5,-4,-3,-2,-1,1,2,3,4,5]:
                errors=[]
                for r,c in [(10,10),(40,40),(70,70)]:
                    a=np.asarray(ref[r,c]);b=np.asarray(ref[r+(scan_axis==0),c+(scan_axis==1)])
                    sa=[slice(None)]*2;sb=[slice(None)]*2
                    sa[image_axis]=slice(max(shift,0), min(64,64+shift))
                    sb[image_axis]=slice(max(-shift,0), min(64,64-shift))
                    av,bv=a[tuple(sa)],b[tuple(sb)]
                    errors.append(float(np.linalg.norm(av-bv)/max(np.linalg.norm(av),1e-15)))
                candidates.append({'image_axis':image_axis,'shift_pixels':shift,'relative_errors':errors,'mean_error':float(np.mean(errors))})
        candidates.sort(key=lambda x:x['mean_error'])
        evidence.append({'scan_axis':scan_axis,'best':candidates[0],'second_best':candidates[1]})
    verified=all(abs(x['best']['shift_pixels'])==3 and x['best']['mean_error']<1e-4 for x in evidence)
    return {'training_only_neighbor_checks':evidence,'three_pixel_step_verified':verified,
            'paper_scan_step_nm':30,'paper_reference_fov_nm':640,
            'derived_pixel_size_nm':10,'coordinate_file_available':False,
            'note':'Array pairing follows upstream same (row,column) indexing. Paper plus 3-pixel overlap supports regular-grid geometry; independent acquisition coordinates absent.'}

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',default='configs/base.yaml')
    args=parser.parse_args();cfg=read_config(args.config)
    out=ROOT/cfg['data']['cache_dir'];out.mkdir(parents=True,exist_ok=True)
    fingerprint=object_hash({'data':cfg['data'],'split':cfg['split'],'seed':cfg['seed']})
    if (out/'manifest.json').exists():
        old=json.loads((out/'manifest.json').read_text())
        if old['config_hash']!=fingerprint or old['preprocessing_version']!=VERSION:
            raise RuntimeError('Existing cache differs; use a new cache directory/version.')
        for name,value in old['cache_sha256'].items():
            if sha256(out/name)!=value: raise RuntimeError(f'Cache corrupted: {name}')
        print('Verified existing cache; no repeated processing.');return
    raw=ROOT/'data/raw';names=['20191008_39_diff.npz','20191008_39_amp_pha_10nm_full.npy']
    sources=[]
    for name in names:
        record=json.loads((raw/(name+'.source.json')).read_text())
        if (raw/name).stat().st_size!=record['bytes'] or sha256(raw/name)!=record['sha256']:
            raise RuntimeError(f'Raw file verification failed: {name}')
        sources.append(record)
    with zipfile.ZipFile(raw/names[0]) as z:
        if z.namelist()!=['arr_0.npy']: raise RuntimeError(f'Unexpected NPZ entries {z.namelist()}')
        with z.open('arr_0.npy') as f: dh=header(f)
        dh['zip_uncompressed_bytes']=z.getinfo('arr_0.npy').file_size
    with (raw/names[1]).open('rb') as f: rh=header(f)
    headers={'diffraction':dh,'reference':rh,'method':'Header read before extraction; NPZ is streamed to a real .npy, then memory mapped.'}
    write_json(out/'array_headers.json',headers);print(json.dumps(headers),flush=True)
    if dh['shape']!=cfg['data']['scan_shape']+cfg['data']['diffraction_shape']: raise RuntimeError('Unexpected diffraction shape')
    if rh['shape']!=cfg['data']['scan_shape']+cfg['data']['label_shape'] or not np.issubdtype(np.dtype(rh['dtype']),np.complexfloating): raise RuntimeError('Unexpected reference shape/type')
    ids,selected,diagnostic_rows,figure_rows=make_split(cfg,out)
    ref=np.load(raw/names[1],mmap_mode='r',allow_pickle=False)
    geometry=geometry_check(ref);write_json(out/'geometry_check.json',geometry)
    if not geometry['three_pixel_step_verified']: raise RuntimeError('Training-reference geometry requires investigation; split not yet accepted')
    expanded=ROOT/'data/cache/raw_diff_arr_0.npy'
    if not expanded.exists() or expanded.stat().st_size!=dh['zip_uncompressed_bytes']:
        temp=expanded.with_suffix('.npy.part')
        print('Streaming decompression to disk; no full NPZ array allocation',flush=True)
        with zipfile.ZipFile(raw/names[0]) as z, z.open('arr_0.npy') as src, temp.open('wb') as dst:
            shutil.copyfileobj(src,dst,length=8*1024*1024)
        temp.replace(expanded)
    diff=np.load(expanded,mmap_mode='r',allow_pickle=False)
    # Entire training region determines the two fixed scalar scales; no dev/test statistics.
    train_tmp=npfmt.open_memmap(out/'training_region_preprocessed.npy',mode='w+',dtype='float32',shape=(len(ids['train']),64,64))
    stats={'audited_label_regions':['train','dev_selected'], 'sealed_label_regions':['adapt','test','excluded_gap'],
           'training_raw_input_min':float('inf'),'training_raw_input_max':-float('inf'),
           'training_amplitude_min':float('inf'),'training_amplitude_max':-float('inf'),
           'training_phase_min':float('inf'),'training_phase_max':-float('inf'),
           'negative_diffraction_values':0,'nonfinite_checked_values':0,'paired_index_method':'same row,column; C-order flatten'}
    for i,sid in enumerate(ids['train']):
        r,c=divmod(int(sid),cfg['data']['scan_shape'][1]);x=np.asarray(diff[r,c]);z=np.asarray(ref[r,c])
        if not np.isfinite(x).all() or not np.isfinite(z).all(): raise FloatingPointError(f'Nonfinite training sample {sid}')
        negatives=int((x<0).sum());stats['negative_diffraction_values']+=negatives
        if negatives: raise ValueError(f'Negative diffraction at {sid}')
        a,p=np.abs(z),np.angle(z)
        for label,v in [('raw_input',x),('amplitude',a),('phase',p)]:
            stats['training_'+label+'_min']=min(stats['training_'+label+'_min'],float(v.min()))
            stats['training_'+label+'_max']=max(stats['training_'+label+'_max'],float(v.max()))
        b=cfg['data']['crop_border']
        reduced=resize(x[b:-b,b:-b],(64,64),preserve_range=True,anti_aliasing=True).astype(np.float32)
        reduced[reduced<cfg['data']['threshold']]=0
        train_tmp[i]=reduced
        if (i+1)%1000==0: print(f'Training-region preprocessing {i+1}/{len(ids["train"])}',flush=True)
    train_tmp.flush()
    positive=np.asarray(train_tmp)[np.asarray(train_tmp)>0]
    input_scale=float(np.quantile(positive,0.99))
    del positive
    amp_scale=stats['training_amplitude_max']*1.05
    if not input_scale>0 or not amp_scale>0: raise ValueError('Invalid training scale')
    stats['training_preprocessed_input_min']=float(train_tmp.min());stats['training_preprocessed_input_max']=float(train_tmp.max())
    scales={'input_divisor':input_scale,'amplitude_divisor':amp_scale,'amplitude_restore':'prediction * amplitude_divisor',
            'input_rule':cfg['data']['input_scale'],'amplitude_rule':cfg['data']['amplitude_scale'],
            'fit_region':'all 10000 base-training-region patches only','clipping':False}
    write_json(out/'scales.json',scales)
    train_lookup={int(sid):i for i,sid in enumerate(ids['train'])}
    for name in ['train','dev']:
        arrs={k:npfmt.open_memmap(out/f'{name}_{k}.npy',mode='w+',dtype='float32',shape=(len(selected[name]),64,64)) for k in ['x','amp','phase']}
        above=0
        for i,sid in enumerate(selected[name]):
            r,c=divmod(int(sid),cfg['data']['scan_shape'][1])
            if name=='train': x=train_tmp[train_lookup[int(sid)]]
            else:
                rawx=np.asarray(diff[r,c])
                if not np.isfinite(rawx).all() or (rawx<0).any(): raise ValueError('Invalid development diffraction')
                b=cfg['data']['crop_border'];x=resize(rawx[b:-b,b:-b],(64,64),preserve_range=True,anti_aliasing=True).astype(np.float32)
                x[x<cfg['data']['threshold']]=0
            z=np.asarray(ref[r,c])
            if not np.isfinite(z).all(): raise ValueError('Invalid development reference')
            arrs['x'][i]=x/input_scale
            arrs['amp'][i]=np.abs(z)/amp_scale
            arrs['phase'][i]=np.angle(z)
            above+=int((arrs['amp'][i]>1).sum())
        for v in arrs.values(): v.flush()
        stats[name+'_amplitude_above_sigmoid_count']=above
        stats[name+'_pixels']=len(selected[name])*64*64
    del train_tmp
    (out/'training_region_preprocessed.npy').unlink()  # Reproducible temporary; raw sources are untouched.
    write_json(out/'data_audit.json',stats)
    files=[p.name for p in out.glob('*.npy')]+['split.csv','split_manifest.json','geometry_check.json','scales.json','data_audit.json']
    manifest={'preprocessing_version':VERSION,'config_hash':fingerprint,'sources':sources,'configuration':cfg,
              'scales':scales,'diagnostic_rows':diagnostic_rows,'figure_rows':figure_rows,
              'cache_sha256':{n:sha256(out/n) for n in files},'implementation_sha256':sha256(Path(__file__)),
              'final_test_read_or_evaluated':False}
    write_json(out/'manifest.json',manifest)
    print(json.dumps({'cache':str(out),'scales':scales,'audit':stats}),flush=True)

if __name__=='__main__': main()
