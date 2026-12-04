"""Local file and frame-count utilities used by the frozen public programs."""
import contextlib
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

import numpy as np


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def arrhash(a):
    return hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()


def save(path,obj):
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        check(read(path)==obj,f"Conflicting existing record: {path}")
        return
    with tempfile.NamedTemporaryFile("w",dir=path.parent,delete=False) as f:
        json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.write("\n")
    os.replace(f.name,path)


def table(path,rows):
    with Path(path).open("x",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


@contextlib.contextmanager
def count_fft(module):
    count = {"forward":0,"adjoint":0}
    def measured(fn, role):
        def apply(a,*args,**kwargs):
            result = fn(a,*args,**kwargs)
            count[role] += math.prod(a.shape[:-2])
            return result
        return apply
    with patch.object(module,"fft2",measured(module.fft2,"forward")), patch.object(module,"ifft2",measured(module.ifft2,"adjoint")):
        yield count


def public_reads(allowed):
    """Record and allowlist numerical-file reads in this dedicated process."""
    allowed = {Path(p).resolve() for p in allowed}
    used = set()
    def audit(event,args):
        if event in ("socket.connect","socket.getaddrinfo"):
            raise PermissionError("Offline numerical process")
        if event!="open" or not isinstance(args[0],(str,bytes)):
            return
        p = Path(os.fsdecode(args[0]))
        if p.suffix.lower() not in (".npz",".npy",".pth",".pt",".h5",".hdf5",".mat"):
            return
        if args[2] & (os.O_WRONLY|os.O_RDWR|os.O_CREAT):
            return
        p = p.resolve()
        if p not in allowed:
            raise PermissionError(f"Unexpected numerical input {p}")
        used.add(p.name)
    sys.addaudithook(audit)
    return used
