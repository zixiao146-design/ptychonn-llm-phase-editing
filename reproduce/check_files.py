"""Verify byte hashes of all public experiment inputs, sealed evidence and numerical configs."""
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
if __name__ == '__main__':
    files = json.loads((root/'docs/artifact_sha256.json').read_text(encoding='utf-8'))
    for name, expected in files.items():
        with (root/name).open('rb') as source:
            digest = hashlib.sha256()
            for block in iter(lambda:source.read(1024*1024), b''):
                digest.update(block)
        if digest.hexdigest()!=expected:
            raise SystemExit('SHA-256 differs: '+name)
    print(f'{len(files)} published numerical inputs, records, figures and configurations verified.')
