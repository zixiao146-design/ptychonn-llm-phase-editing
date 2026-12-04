"""Construction-only signed experience, immutable indexes, equal record formats."""
import collections
import math
import re
from pathlib import Path
import numpy as np
from .records import RUN, compact, digest, load, store
from .trajectory import Ledger, earlier
from .programs import measurements


def _state(row,prev,progress):
    v=measurements(row,prev,progress)
    return [row["feedback"]["S"],v["source_excess"],v["target_excess"],
            v["delta_s"],v["edge_ratio"],v["energy_ratio"],progress]


def _tags(task,base,fb):
    catalog=load(RUN/"data/catalog.json")["tasks"][task]
    return [str(catalog.get(k,"unknown")).lower() for k in ("kind","object_family","acquisition")]+[
        base,"feasible" if fb["feasible"] else "infeasible","low-edge" if fb["S"]<1 else "high-edge"]


def freeze_library(matrix):
    out=RUN/"memory/library.json"
    if out.exists():return load(out)
    library=[]
    tracks=[c for c in matrix if c["stage"]=="experience"]
    for c in tracks:
        folder=RUN/"cells"/c["cell_id"]
        if not (folder/"selected.json").exists():raise RuntimeError("construction incomplete: "+c["cell_id"])
        db=Ledger(folder)
        try:rows=db.rows()
        finally:db.close()
        if len(rows)!=49:raise ValueError("experience missing actions")
        for a,b in zip(rows,rows[1:]):
            prior=rows[max(0,a["slot"]-1)]
            f=a["feedback"];g=b["feedback"]
            src=lambda fb:max(v["excess"] for k,v in fb["caps"].items() if k.startswith(("D_seen","H_seen")))
            library.append(dict(id=f'{c["cell_id"]}/{b["slot"]}',scope="observed association",
                task=c["task"],base=c["base"],tags=_tags(c["task"],c["base"],f),state=_state(a,prior["feedback"]["S"],a["slot"]/48),
                observed_before={k:f[k] for k in ("S","feasible","violation")},
                observed_after={k:g[k] for k in ("S","feasible","violation")},
                source_before=src(f),source_after=src(g),action=b["action"],delta_S=g["S"]-f["S"],
                rollback=b["action"]["op"]=="rollback",cost={"score":b["cost"],"gradient":b["gradient_cost"]},
                evidence=str((folder/"trajectory.sqlite").relative_to(RUN)),slot=b["slot"]))
    return store(out,dict(version="construction-only/v1",trajectories=len(tracks),rows=library))


def retrieve(library,mode,task,base,row,previous,progress):
    if mode=="M0":return []
    tags=set(_tags(task,base,row["feedback"]))
    q=np.asarray(_state(row,previous,progress))
    rows=[r for r in library["rows"] if r["task"]!=task]
    mat=np.array([r["state"] for r in rows])
    scale=np.maximum(np.quantile(mat,.75,axis=0)-np.quantile(mat,.25,axis=0),[.05,.01,.01,.005,.1,.08,.1])
    dist=np.linalg.norm(np.clip((mat-q)/scale,-5,5),axis=1)
    categorical=np.array([len(tags.intersection(r["tags"]))/len(tags.union(r["tags"])) for r in rows])
    if mode=="M1":order=sorted(range(len(rows)),key=lambda i:(-categorical[i],rows[i]["id"]))
    elif mode=="M2":order=sorted(range(len(rows)),key=lambda i:(dist[i]-.4*categorical[i],rows[i]["id"]))
    elif mode=="M3":order=sorted(range(len(rows)),key=lambda i:(-dist[i]+.4*categorical[i],rows[i]["id"]))
    else:raise ValueError(mode)
    result=[];used=set()
    for i in order:
        r=rows[i];track=r["id"].split("/")[0]
        if track in used:continue
        used.add(track)
        a=r["action"]
        # Same fields, fixed precision and character width for M1/2/3. No raw
        # destination evidence is copied into a mutable cross-task index.
        card={"id":r["id"],"base":r["base"],"state":[round(v,4) for v in r["state"]],
              "op":a["op"],"blocks":a.get("blocks"),"lr":a.get("lr"),"kind":a.get("kind"),"recipe":a.get("recipe"),
              "delta_S":round(r["delta_S"],6),"feasible_after":r["observed_after"]["feasible"],
              "change_source_cap_margin":round(r["source_after"]-r["source_before"],6),
              "evidence":"observational"}
        serial=compact(card)
        if len(serial)>570:raise ValueError("experience card exceeded frozen display envelope")
        result.append(serial.ljust(570))
        if len(result)==3:break
    return result
