"""Reconstruct course report Tables 1–3 using only Python's standard library."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
FORMAL = ROOT / "evidence/formal"
LFP = ROOT / "evidence/lfp"
FORMAL_KEYS = ("phase_one_minus_cos", "phase_circular_mae_rad", "complex_relative_l2", "amplitude_mae")
OPTICAL_KEYS = ("E_profile", "E_contrast", "predicted_amp_TV")
BASES = ("B_new1", "B_new2")
METHODS = ("zero", "mean_map", "Adam", "rule", "M0", "M2")


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def unique(rows, fields):
    result = {}
    for row in rows:
        key = tuple(row[f] for f in fields)
        if key in result:
            raise ValueError(f"Duplicate record {key}")
        result[key] = row
    return result


def compare(value, expected, key, tolerance=1e-12):
    difference = abs(value - float(expected))
    if not math.isfinite(difference) or difference > tolerance:
        raise ValueError(f"{key}: computed {value}, archived {expected}, error {difference}")
    return difference


def table1():
    raw = unique(read_csv(FORMAL / "final_test_raw.csv"), ("condition", "method", "run_id"))
    expected = unique(read_csv(FORMAL / "final_test_summary.csv"), ("condition", "method", "metric"))
    if len(raw) != 20:
        raise ValueError("Expected one shared frozen model and nine adapted models in two conditions")
    rows, deviations = [], []
    for condition in ("noisy", "clean"):
        for method in ("frozen", "random", "adam", "llm"):
            repeats = ["shared_once"] if method == "frozen" else ["R1", "R2", "R3"]
            row = {"condition": condition, "method": method, "n": len(repeats)}
            for key in FORMAL_KEYS:
                values = [float(raw[condition, method, r][key]) for r in repeats]
                reference = expected[condition, method, key]
                row[key] = mean(values)
                deviations.append(compare(row[key], reference["mean"], (condition, method, key)))
                if int(reference['n']) != len(repeats):
                    raise ValueError("Inconsistent replication count")
                if len(repeats) > 1:
                    row[key+"_sd"] = stdev(values)
                    deviations.append(compare(row[key+"_sd"], reference["sample_std"], key+"_sd"))
            rows.append(row)
    return {"table1": rows, "max_abs_difference": max(deviations)}


def tables23():
    raw = unique(read_csv(LFP / "query_trajectories.csv"), ("base", "method"))
    expected = unique(read_csv(LFP / "query_summary.csv"), ("base", "method"))
    archived_pairs = unique(read_csv(LFP / "memory_pairs.csv"), ("base", "trajectory"))
    method_rows, pairs, differences = [], [], []
    for base in BASES:
        for method in METHODS:
            labels = [f"{method}_{i}" for i in range(1,4)] if method in ("M0","M2") else [method]
            group = [raw[base, label] for label in labels]
            ref = expected[base, method]
            if int(ref["trajectories"]) != len(labels) or any(r["domain"]!="Q_seen" or int(r["frames"])!=128 for r in group):
                raise ValueError(f"Unexpected unit or domain: {base}, {method}")
            row = {"base":base, "method":method, "n":len(labels)}
            for k in (*OPTICAL_KEYS, "boundary_missing","boundary_reference"):
                values = [float(r[k]) for r in group]
                row[k] = mean(values)
                differences.append(compare(row[k], ref[k], (base,method,k)))
                if len(values)>1:
                    differences.append(compare(stdev(values),ref[k+"_sample_sd"],(base,method,k,"sd")))
            method_rows.append(row)
        delta = []
        for i in range(1, 4):
            a = float(raw[base,f"M0_{i}"]["E_profile"])
            b = float(raw[base,f"M2_{i}"]["E_profile"])
            pair = archived_pairs[base,str(i)]
            for value, key in ((a,"M0_E_profile"),(b,"M2_E_profile"),(b-a,"delta_E_profile")):
                differences.append(compare(value,pair[key],(base,i,key)))
            delta.append(b-a)
        pairs.append({"base":base, "M2_minus_M0_profile_rad":delta, "mean":mean(delta),
                      "paired_mean_crosscheck":compare(mean(delta),mean(float(archived_pairs[base,str(i)]["delta_E_profile"]) for i in (1,2,3)),base)})
    return {"table2":method_rows, "table3":pairs, "max_abs_difference":max(differences)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--table", choices=("all","1","23"), default="all")
    ap.add_argument("--json",action="store_true")
    args = ap.parse_args()
    results = {}
    if args.table in ("all","1"):
        results["formal"] = table1()
    if args.table in ("all","23"):
        results["lfp"] = tables23()
    if args.json:
        print(json.dumps(results,indent=2,allow_nan=False))
        return
    if "formal" in results:
        print("表 1 · 同一扫描的封存测试（1521 个位置），相位 MAE 单位 rad")
        print("输入    方法      n      周期 J     相位 MAE     复场 L2     振幅 MAE")
        for r in results["formal"]["table1"]:
            print(f"{r['condition']:<7} {r['method']:<7} {r['n']:1d}   "+"   ".join(f"{r[k]:.6f}" for k in FORMAL_KEYS))
    if "lfp" in results:
        print("表 2 · LFP 已见查询区 128 帧，剖面/对比误差单位 rad")
        print("基座      方法       n     剖面误差   对比误差    衍射 TV")
        for r in results["lfp"]["table2"]:
            print(f"{r['base']:<8} {r['method']:<8} {r['n']}    "+"   ".join(f"{r[k]:.6f}" for k in OPTICAL_KEYS))
        print("表 3 · 三条配对轨迹 M2 减 M0 的剖面误差及均值（rad）")
        for r in results["lfp"]["table3"]:
            print(r["base"],*(f"{v:+.5f}" for v in r["M2_minus_M0_profile_rad"]),f"均值 {r['mean']:+.5f}")
    print("与封存表的最大绝对差", {k:r["max_abs_difference"] for k,r in results.items()})


if __name__ == "__main__":
    main()
