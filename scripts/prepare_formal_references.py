"""Create byte-identical run-local references to the already locked shared protocol."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.formal import OUT,RUNS,verify_lock
from src.common import sha256

if __name__=='__main__':
    verify_lock();source=OUT/'locked_protocol.json'
    for run in RUNS:
        target=OUT/run/'locked_protocol.json'
        if target.exists():assert sha256(target)==sha256(source)
        else:target.write_bytes(source.read_bytes())
    print('All run-local protocol references match the immutable shared protocol.')
