"""Forward-score sealed PtychoNN states on the published course inputs."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.edit_space import PhaseEditor
from src.metrics import Accumulator
from src.model import PtychoNN
from src.lfp import propagation, structure
from reproduce.tables import BASES, FORMAL_KEYS, OPTICAL_KEYS, compare, read_csv, unique


def get_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def hashfile(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def read_state(path,sha):
    if hashfile(path)!=sha:
        raise ValueError(f"Checkpoint SHA-256 mismatch: {path.name}")
    return torch.load(path, map_location="cpu", weights_only=True)


def infer(model, x, multiplier, device):
    model.eval()
    amp,phase=[],[]
    with torch.inference_mode():
        for offset in range(0,len(x),32):
            batch=torch.from_numpy(x[offset:offset+32]).to(device,dtype=torch.float32)
            a,p=model(batch*multiplier)
            amp.append(a.cpu().numpy())
            phase.append(p.cpu().numpy())
    return np.concatenate(amp), np.concatenate(phase)


def standard_score(a,p,data,scale):
    score=Accumulator(scale)
    score.update(a,p,data["amplitude"],data["phase"])
    metrics = score.result()
    return {k:metrics[k] for k in FORMAL_KEYS}


def read_arrays(path):
    with np.load(path,allow_pickle=False) as f:
        return {k:f[k] for k in f.files}


def formal(device,proposal_only):
    assets=ROOT/"assets/formal"
    records=ROOT/"evidence/formal"
    cfg=get_json(assets/"inference.json")
    model=PtychoNN().to(device)
    model.load_state_dict(read_state(assets/"base.pth",cfg["base_sha256"]))
    editor=PhaseEditor(model)
    selected=get_json(records/"selected.json")
    example=get_json(records/"r1_proposal_19.json")
    case=read_arrays(assets/"r1_fit.npz")
    effect=editor.apply(example["coefficients"])
    for key in ("target_sha256","bias_sha256","base_target_sha256","changed_target_elements"):
        if effect[key]!=example["effect"][key]: raise ValueError(f"R1 tensor audit: {key}")
    assert effect["noneditable_tensors_unchanged"] and effect["changed_target_elements"]==576
    a,p=infer(model,case["noisy"],cfg["input_multiplier"],device)
    actual=standard_score(a,p,case,cfg["amplitude_scale"])
    diffs=[compare(actual[k],example["fit_metrics"][k],("R1 fit",k),1e-6) for k in FORMAL_KEYS]
    result={"proposal":{"candidate":"R1/llm_19","fit_count":len(p),"coefficients":example["coefficients"],
                        "target_sha256":effect["target_sha256"],"changed":effect["changed_target_elements"],
                        "delta_weight_l2":effect["target_delta_l2"],"fit":actual,"selection_J":selected["R1/llm"]["selection_J"],
                        "max_abs_difference":max(diffs)}}
    if proposal_only:return result
    data=read_arrays(assets/"test.npz")
    if len(np.unique(data["sample_ids"]))!=1521:raise ValueError("Test cohort changed")
    raw=unique(read_csv(records/"final_test_raw.csv"),("run_id","method","condition"))
    rows=[];base_amplitudes={}
    for label,rec in [("shared_once/frozen",None),*selected.items()]:
        if rec:
            edit=editor.apply(rec["coefficients"])
            if edit["target_sha256"]!=rec["target_digest"]:raise ValueError(label)
        else:
            editor.restore()
        for condition in ("clean","noisy"):
            a,p=infer(model,data[condition],cfg["input_multiplier"],device)
            if rec is None:base_amplitudes[condition]=a.copy()
            if not np.array_equal(a,base_amplitudes[condition]):raise ValueError("Amplitude changed by a phase-only edit")
            actual=standard_score(a,p,data,cfg["amplitude_scale"])
            baseline=raw[(*label.split("/"),condition)]
            err=max(compare(actual[k],baseline[k],(label,condition,k),1e-6) for k in FORMAL_KEYS)
            rows.append({"model":label,"condition":condition,"n":len(p),"metrics":actual,"max_abs_difference":err})
    result.update(rows=rows,max_abs_difference=max(r["max_abs_difference"] for r in rows))
    return result


def state_uid(state):
    digest=hashlib.sha256()
    for name,tensor in sorted(state.items()):
        digest.update(name.encode())
        digest.update(hashlib.sha256(tensor.detach().cpu().numpy().tobytes("C")).digest())
    return digest.hexdigest()


def optical(device):
    folder=ROOT/"assets/lfp"
    config=get_json(folder/"inference.json")
    query=read_arrays(folder/"query.npz")
    if len(np.unique(query["ids"]))!=128:raise ValueError("Unexpected LFP query cohort")
    reference=np.angle(query["z"])
    roi=structure.locations(reference)
    probe=np.load(folder/"probe.npy",allow_pickle=False)
    support_ref=np.concatenate([np.angle(read_arrays(folder/(s+".npz"))["z"]) for s in ("F1","F2")])
    mean_map=np.angle(np.exp(1j*support_ref.astype("f8")).mean(0))
    archived=unique(read_csv(ROOT/"evidence/lfp/query_trajectories.csv"),("base","method"))
    rows=[]
    for base in BASES:
        spec=config[base]
        initial=read_state(folder/spec["file"],spec["sha256"])
        network=PtychoNN().to(device).eval()
        seen={}
        for name,entry in spec["selected"].items():
            key=entry["uid"],entry["post"]
            if key not in seen:
                state=dict(initial)
                if entry.get("head_file"):
                    head=read_arrays(folder/entry["head_file"])
                    if set(head)!={k for k in initial if k.startswith("decoder2.")}:raise ValueError("Unexpected decoder keys")
                    state.update({k:torch.from_numpy(v) for k,v in head.items()})
                if state_uid(state)!=entry["uid"]:raise ValueError("State differs from sealed full network")
                network.load_state_dict(state)
                x=query["x"][:,None]
                amplitude,phase=infer(network,x,spec["multiplier"],device)
                phase=phase[:,0]
                if entry["post"]=="mean_map":
                    phase=np.broadcast_to(mean_map,phase.shape)
                field=amplitude[:,0]*spec["amplitude_scale"]*np.exp(1j*phase.astype("f8"))
                predicted=propagation.intensity(field,probe)
                # Follow the recorded FP32 input conversion and its inverse for the detector comparator.
                obs=(query["x"]*np.float32(spec["multiplier"]))/np.float32(spec["multiplier"])
                tv=propagation.residual(obs,predicted)[0]
                metrics=structure.score(phase,reference,roi)
                seen[key]={"E_profile":metrics["E_profile"],"E_contrast":metrics["E_contrast"],
                           "boundary_missing":metrics["boundary_missing"],"boundary_reference":metrics["boundary_reference"],
                           "predicted_amp_TV":float(tv.mean())}
            actual=seen[key]
            err=max(compare(actual[k],archived[base,name][k],(base,name,k),0 if k.startswith("boundary") else 1e-6) for k in actual)
            rows.append({"base":base,"method":name,"n":len(query["ids"]),"metrics":actual,"max_abs_difference":err})
    return {"rows":rows,"max_abs_difference":max(r["max_abs_difference"] for r in rows)}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--study",choices=("proposal","formal","lfp","all"),default="proposal")
    ap.add_argument("--device",choices=("cpu","mps"),default="cpu")
    ap.add_argument("--json",action="store_true")
    args=ap.parse_args()
    if args.device=="mps" and not torch.backends.mps.is_available():ap.error("MPS unavailable; select --device cpu explicitly")
    if args.device=="cpu":torch.set_num_threads(min(4,torch.get_num_threads()))
    start=time.monotonic()
    report={"device":args.device,"torch":str(torch.__version__),"dtype":"float32"}
    if args.study in ("formal","proposal","all"):report["formal"]=formal(args.device,args.study=="proposal")
    if args.study in ("lfp","all"):report["lfp"]=optical(args.device)
    report["elapsed_s"]=time.monotonic()-start
    if args.json:
        print(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False))
        return
    if "formal" in report:
        f=report["formal"];case=f["proposal"]
        print("R1 第 19 次真实提案:",case["coefficients"],"改变权重",case["changed"])
        print("重算 fit J =",case["fit"]["phase_one_minus_cos"],"归档最大绝对差",case["max_abs_difference"])
        if "rows" in f:print("八维封存测试:",len(f["rows"]),"个模型/条件，每个 1521 帧，最大绝对差",f["max_abs_difference"])
    if "lfp" in report:
        f=report["lfp"]
        for row in f["rows"]:
            if row["method"]=="Adam":print(row["base"],row["method"],row["metrics"])
        print("两基座及各条策略选中模型:",len(f["rows"]),"个方法/轨迹，各 128 帧，最大绝对差",f["max_abs_difference"])
    print("设备",args.device,"耗时",round(report["elapsed_s"],2),"s")


if __name__=="__main__":
    main()
