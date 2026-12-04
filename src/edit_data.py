"""Fixed adaptation split and Poisson perturbation; no final-test data access."""
import csv
import time
from pathlib import Path
import numpy as np
from skimage.transform import resize
from .common import ROOT, write_json, sha256


def region_ids(region):
    r0,r1,c0,c1=region
    return np.asarray([r*161+c for r in range(r0,r1) for c in range(c0,c1)],dtype=np.int64)


def make_adaptation_split(cfg,out):
    target=Path(out)/'data';target.mkdir(parents=True,exist_ok=True)
    if (target/'split.json').exists():raise RuntimeError('Split already exists')
    ad=cfg['adaptation'];chosen={}
    original={int(r['sample_id']):r['region'] for r in csv.DictReader((ROOT/'data/cache/base_v1/split.csv').open())}
    for name in ['fit','selection']:
        ids=region_ids(ad[name+'_region'])
        assert all(original[int(i)]=='adapt' for i in ids)
        chosen[name]=np.random.default_rng(ad[name+'_seed']).choice(ids,ad['samples_per_set'],replace=False)
        assert len(np.unique(chosen[name]))==256
        np.save(target/(name+'_ids.npy'),chosen[name])
    assert not set(chosen['fit']) & set(chosen['selection'])
    f=ad['fit_region'];s=ad['selection_region']
    axis_steps=[max(0,s[0]-(f[1]-1),f[0]-(s[1]-1)),max(0,s[2]-(f[3]-1),f[2]-(s[3]-1))]
    assert max(axis_steps)*30>=640
    record={'regions':{k:ad[k+'_region'] for k in ['fit','gap','selection']},
            'pool_counts':{k:len(region_ids(ad[k+'_region'])) for k in ['fit','gap','selection']},
            'sample_count':256,'fit_seed':ad['fit_seed'],'selection_seed':ad['selection_seed'],
            'ordering':ad['order'],'calibration_fit_rows':list(range(64)), 'figure_rows':ad['figure_rows'],
            'ids':{k:v.tolist() for k,v in chosen.items()},
            'id_file_sha256':{k:sha256(target/(k+'_ids.npy')) for k in chosen},
            'minimum_axis_separation_steps':axis_steps,'minimum_separating_center_nm':max(axis_steps)*30,
            'reference_fov_nm':640,'direct_reference_window_overlap':False,
            'scope':'Same scan and common ePIE reference; nominal regular grid corroborated in base_v1; not statistical independence',
            'test_labels_accessed':False}
    write_json(target/'split.json',record)
    with (target/'samples.csv').open('w',newline='') as file:
        writer=csv.writer(file);writer.writerow(['subset','order','sample_id','scan_row','scan_col'])
        for name,ids in chosen.items():
            for i,sid in enumerate(ids):writer.writerow([name,i,int(sid),int(sid)//161,int(sid)%161])
    return record


def prepare_subset(name,cfg,out,base,meta):
    if name not in ['fit','selection']:raise ValueError('Only adaptation fit/selection allowed')
    out=Path(out);target=out/'data'/name
    if target.exists():raise RuntimeError('Subset already prepared')
    ids=np.load(out/'data'/(name+'_ids.npy'),allow_pickle=False)
    allowed=set(region_ids(cfg['adaptation'][name+'_region']))
    if any(int(i) not in allowed for i in ids):raise RuntimeError('Data boundary violation')
    # mmap only these exact coordinates; never extract final-test labels.
    raw=np.load(ROOT/'data/cache/raw_diff_arr_0.npy',mmap_mode='r',allow_pickle=False)
    ref=np.load(ROOT/'data/raw/20191008_39_amp_pha_10nm_full.npy',mmap_mode='r',allow_pickle=False)
    assert raw.shape==(161,161,256,256) and ref.shape==(161,161,64,64)
    gain=meta['scales']['input_divisor'];amp_scale=meta['scales']['amplitude_divisor']
    target.mkdir();x=[];a=[];p=[];start=time.perf_counter()
    for sid in ids:
        r,c=divmod(int(sid),161)
        im=np.asarray(raw[r,c]);z=np.asarray(ref[r,c])
        if (im<0).any() or not np.isfinite(im).all() or not np.isfinite(z).all():raise FloatingPointError('Invalid raw data')
        reduced=resize(im[32:-32,32:-32],(64,64),preserve_range=True,anti_aliasing=True).astype(np.float32)
        reduced[reduced<3]=0
        x.append(reduced/gain);a.append(np.abs(z)/amp_scale);p.append(np.angle(z))
    arrays={'clean':np.stack(x)[:,None],'amplitude':np.stack(a)[:,None],'phase':np.stack(p)[:,None]}
    for key,arr in arrays.items():
        assert arr.dtype==np.float32
        np.save(target/(key+'.npy'),arr)
    record={'subset':name,'ids_sha256':sha256(out/'data'/(name+'_ids.npy')),
            'sources':meta['sources'],'base_cache_manifest_sha256':sha256(ROOT/base['data']['cache_dir']/'manifest.json'),
            'preprocessing_version':meta['preprocessing_version'],'implementation_sha256':sha256(Path(__file__)),
            'scales':meta['scales'],'preprocessing':'crop32 -> antialias preserve_range resize64 -> FP32 -> threshold <3 -> divide fixed gain',
            'arrays':{k:{'sha256':sha256(target/(k+'.npy')),'shape':list(v.shape),'dtype':str(v.dtype)} for k,v in arrays.items()},
            'seconds':time.perf_counter()-start,'reference':'ePIE complex reconstruction; amplitude modulus and phase radians',
            'test_accessed':False}
    write_json(target/'manifest.json',record)
    return record


def poisson_inputs(clean,ids,k,cfg,gain):
    if k not in cfg['noise']['candidate_k']:raise ValueError('Unregistered noise level')
    index=cfg['noise']['candidate_k'].index(k);result=np.empty_like(clean)
    for i,sid in enumerate(ids):
        rng=np.random.default_rng(np.random.SeedSequence([cfg['noise']['seed'],int(sid),index]))
        x=np.asarray(clean[i],dtype=np.float32)*np.float32(gain)
        if not np.isfinite(x).all() or (x<0).any():raise ValueError('Poisson requires finite nonnegative intensity')
        intensity=(rng.poisson(float(k)*x).astype(np.float32)/np.float32(k))
        result[i]=intensity/np.float32(gain)
    return result


def load_subset(out,name,noisy=False):
    if name not in ['fit','selection']:raise ValueError('Final test inaccessible')
    path=Path(out)/'data'/name
    return tuple(np.load(path/(key+'.npy'),mmap_mode='r',allow_pickle=False)
                 for key in [('noisy' if noisy else 'clean'),'amplitude','phase'])
