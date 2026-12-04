"""从一份公开测量 NPZ 离线重建 64×64 复透射场，并生成自包含 HTML。"""
import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shlex
import subprocess
import sys
import tempfile
import time
import zipfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from runtime import libraries


def run(args):
    start = time.perf_counter()
    started = datetime.now(timezone.utc).isoformat()
    src, dst = args.input.resolve(), args.out.resolve()
    if dst.exists() and (not dst.is_dir() or any(dst.iterdir())):
        raise ValueError(f"输出目录已存在且非空，或是普通文件：{dst}。请指定新的目录或空目录。")
    for env in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[env] = "1"
    with ExitStack() as stack:
        mpl_config = stack.enter_context(tempfile.TemporaryDirectory(prefix="ptycho009-mpl-"))
        os.environ["MPLCONFIGDIR"] = mpl_config
        backend = stack.enter_context(libraries())
        import numpy as np
        from scipy import fft
        from common import check, count_fft, public_reads, save, sha, table
        from engine import CFG, solve
        from export import export
        from input_contract import CONDITIONS, VERSION, canonical_arrays, read_public
        used = public_reads([src])
        with count_fft(fft) as scipy_calls, count_fft(np.fft) as numpy_calls:
            try:
                m, audit = read_public(src)
            except (OSError, ValueError, TypeError, zipfile.BadZipFile, EOFError) as exc:
                msg = str(exc) if not isinstance(exc, zipfile.BadZipFile) else f"输入不是可读取的 NumPy NPZ 或归档损坏：{exc}"
                print(f"输入检查未通过，尚未执行 FFT。\n{msg}", file=sys.stderr)
                print(json.dumps({"stage": "input_validation", "error": msg,
                                  "scipy_fft_frames": scipy_calls, "numpy_fft_frames": numpy_calls,
                                  "solve_started": False}, ensure_ascii=False), file=sys.stderr)
                return 2
            check(scipy_calls == numpy_calls == {"forward": 0, "adjoint": 0}, "输入验证触发了传播")
            dst.parent.mkdir(parents=True, exist_ok=True)
            stage = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix=".ptycho009-", dir=dst.parent)))
            values = [solve(m, "R_to_A_12", i) for i in CFG["initializations"]]
            fields, rows = zip(*values)
            for r in rows:
                if r["status"] != "ok":
                    raise ArithmeticError(f"初值 {r['init']} 求解失败：{r['reason']}")
            summary = export(stage, m, fields, rows, audit["file_sha256"])
        audit.update(sample_name=args.sample_name or src.stem, source_filename=src.name,
                     conventions_declared=args.conventions == "008", conditions=CONDITIONS)
        save(stage/"input_audit.json", audit)
        table(stage/"frame_mapping.csv", audit["frame_mapping"])
        np.savez_compressed(stage/"normalized_input.npz", **canonical_arrays(m))
        rerun = [sys.executable, "-I", "-B", str(HERE/"replay.py"), "--input", str(src), "--out", str(dst)]
        if args.sample_name:
            rerun.extend(["--sample-name", args.sample_name])
        if args.conventions:
            rerun.extend(["--conventions", args.conventions])
        fresh = rerun.copy()
        fresh[fresh.index("--out")+1] = str(dst.with_name(dst.name + "-replay"))
        versions = {k: importlib.metadata.version(k) for k in ("numpy","scipy","matplotlib","pillow","fonttools")}
        implementation = {p.name: sha(p) for p in sorted(HERE.glob("*.py"))}
        implementation["solver.json"] = sha(HERE/"solver.json")
        config = {"version": VERSION, "method": "R_to_A_12", "sweeps": CFG["sweeps"],
                  "initializations": CFG["initializations"], "switch": CFG["models"]["R_to_A_12"],
                  "rpie": CFG["models"]["rpie"], "batch": CFG["models"]["accelerated"],
                  "batch_illumination_floor": 0.02, "momentum_on_switch": 0, "rpie_order_seed": "41900+sweep",
                  "grid": [0,8,16,24,32,40], "coordinates": "[y,x] top-left, canonical row-major",
                  "detector_zero_index": [12,12], "forward_model": "fftshift(fft2(probe*object_patch,norm='ortho'))",
                  "fit": "measured amplitude from sqrt(linear intensity); no per-frame rescaling",
                  "mask_threshold_fraction": 0.08, "precision": "complex64/float32", "fft_workers": 1,
                  "threads": {k: os.environ[k] for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","VECLIB_MAXIMUM_THREADS")},
                  "python": sys.version, "executable": sys.executable, "platform": platform.platform(),
                  "libraries_from": backend, "versions": versions, "code_sha256": implementation,
                  "observed_command": shlex.join(rerun), "fresh_output_replay_command": shlex.join(fresh)}
        save(stage/"run_config.json", config)
        check(scipy_calls == {"forward":2700,"adjoint":2592} and numpy_calls == {"forward":0,"adjoint":0}, "传播账本不符")
        receipt = {"pid": os.getpid(), "started_utc": started, "input_sha256": audit["file_sha256"],
                   "canonical_sha256": audit["canonical_sha256"], "numeric_reads": sorted(used),
                   "solve_records": rows, "solve_fft": {"forward":2592,"adjoint":2592},
                   "prediction_fft": summary["final_prediction_fft"], "scipy_fft_frames": scipy_calls,
                   "numpy_fft_frames": numpy_calls, "seconds_to_numeric_export": time.perf_counter()-start}
        save(stage/"run_receipt.json", receipt)
        # The renderer reads only finished public exports and embeds them into the HTML.
        subprocess.run([sys.executable, "-I", "-B", str(HERE/"report.py"), str(stage)], check=True)
        # Rename atomically on the same filesystem; an existing nonempty directory is never replaced.
        stage.rename(dst)
    print(str(dst/"report.html"))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="公开扫描测量 NPZ")
    parser.add_argument("--out", type=Path, required=True, help="新的或空的结果目录")
    parser.add_argument("--sample-name", help="报告标题中的样品名，默认取输入文件名")
    parser.add_argument("--conventions", choices=["008"], help="声明采集满足 README 的 008 远场、计数、中心与配对约定；省略时标为未声明")
    args = parser.parse_args()
    try:
        return run(args)
    except (OSError, ValueError, ArithmeticError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"重建未完成：{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
