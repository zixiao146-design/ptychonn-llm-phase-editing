"""Prepare original historical runner paths for a new run after full raw preprocessing."""
import hashlib
import json
from pathlib import Path
import shutil

ROOT=Path(__file__).resolve().parents[1]
SETUP=ROOT/'evidence/formal/setup'


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def install(source, target):
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():
        if sha(target)!=sha(source):raise ValueError(f'Different existing {target.name}')
    else:
        shutil.copyfile(source,target)


def main():
    if (ROOT/'runs/editing_formal_v1/locked_protocol.json').exists():
        raise ValueError('Use a fresh checkout for a new search')
    prior=json.loads((SETUP/'cache_manifest.json').read_text())
    bundle=json.loads((SETUP/'base_bundle.json').read_text())
    actual_path=ROOT/bundle['cache_manifest']
    actual=json.loads(actual_path.read_text())
    for key in ('config_hash','scales','preprocessing_version','sources'):
        if prior[key]!=actual[key]:
            raise ValueError(f'Preprocessing mismatch in {key}')
    for name,expected in prior['cache_sha256'].items():
        if name.endswith('.npy') or name=='split.csv':
            if sha(actual_path.parent/name)!=expected:raise ValueError(f'Different array or split: {name}')
    if sha(ROOT/'assets/formal/base.pth')!=bundle['checkpoint_sha256']:raise ValueError('Different base')
    install(ROOT/'assets/formal/base.pth',ROOT/bundle['checkpoint'])
    pilot=ROOT/'runs/editing_pilot_r1'
    install(SETUP/'engineering.json',pilot/'engineering/acceptance.json')
    bundle['cache_manifest_sha256']=sha(actual_path)
    dest=pilot/'base_bundle.json'
    if dest.exists() and json.loads(dest.read_text())!=bundle:raise ValueError('Existing base bundle differs')
    if not dest.exists():dest.write_text(json.dumps(bundle,ensure_ascii=False,indent=2)+'\n')
    print('Checked the raw-derived split, training arrays and sealed W0. Ready for --stage init.')


if __name__=='__main__':
    main()
