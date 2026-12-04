"""Validate public NPZ headers, then pass coordinate-sorted pairs to the frozen 008 reader."""
import hashlib
import io
import json
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
from common import arrhash
from load_input import measurement

GRID = tuple((y, x) for y in range(0, 41, 8) for x in range(0, 41, 8))
SCHEMA = {
    "shape": ((2,), "iu", "物体尺寸，整数 [64,64]"),
    "positions": ((36, 2), "iu", "每帧探针左上角的整数像素 [y,x]"),
    "intensity": ((36, 24, 24), "fiu", "与坐标逐行配对的 36 帧线性远场强度"),
    "probe": ((24, 24), "c", "在本次测量计数标度下标定的已知单模复探针"),
    "illumination": ((64, 64), "fiu", "探针平移累积的照明"),
    "mask": ((64, 64), "bifu", "固定有效照明掩膜"),
}
REQUIRED = ("intensity", "probe", "positions", "shape")
CONDITIONS = [
    "薄复透射样品、单模相干照明，记录探针与样品乘积的标量远场衍射。",
    "探针已独立标定，在全部位置保持不变。探针与物体采用同一像素网格和方向。",
    "每帧与同行坐标配对，坐标以物体左上为原点，先 y 后 x，向下、向右递增。",
    "每帧为线性强度计数，直流位于零基 (12,12)，探测器轴向、中心化和采样与正交归一化 FFT 相符。",
    "探针功率与强度共用计数标度，保留帧间曝光关系。背景、饱和、坏点、裁切和任意强度变换均需由采集方核实。",
]
VERSION = "0.1.0"
PROBE_008_SHA256 = "a1f64a97cd508ce17b26db0cc7d6501606794be44447a3f4f07b9700aab62474"


def array_header(file):
    version = np.lib.format.read_magic(file)
    if version == (1, 0):
        return np.lib.format.read_array_header_1_0(file)
    if version in ((2, 0), (3, 0)):
        return np.lib.format.read_array_header_2_0(file)
    raise ValueError(f"未支持的 NPY 版本 {version}")


def inspect_headers(archive):
    names = archive.namelist()
    known = {name + ".npy": name for name in SCHEMA}
    errors = [f"缺少 {k}，请提供{SCHEMA[k][2]}。" for k in REQUIRED if k + ".npy" not in names]
    for name, n in Counter(names).items():
        if name not in known:
            errors.append(f"未支持的归档字段 {name!r}，请导出仅含公开测量字段的 NPZ。")
        elif n != 1:
            errors.append(f"字段 {name!r} 在归档中出现 {n} 次，请保留唯一数组。")
    info = {}
    for member in names:
        if member not in known or known[member] in info:
            continue
        key = known[member]
        expected, kinds, desc = SCHEMA[key]
        try:
            with archive.open(member) as f:
                shape, _, dtype = array_header(f)
        except (ValueError, EOFError, OSError) as exc:
            errors.append(f"无法读取 {key} 的 NPY 头部：{exc}")
            continue
        info[key] = {"shape": list(shape), "dtype": str(dtype), "kind": dtype.kind}
        if shape != expected:
            single = " 单帧强度无法用于本版扫描重建。" if key == "intensity" and shape in ((24,24),(1,24,24)) else ""
            errors.append(f"{key} 实际形状 {shape}，需要 {expected}（{desc}）。{single}")
        if dtype.kind not in kinds:
            errors.append(f"{key} 实际类型 {dtype}，需要{desc}，允许的 NumPy 类型类别为 {kinds}。")
    return info, errors


def coordinate_order(positions):
    rows = {}
    errors = []
    for i, pair in enumerate(positions):
        pair = tuple(map(int, pair))
        rows.setdefault(pair, []).append(i)
        if pair not in GRID:
            outside = min(pair) < 0 or max(pair) > 40
            cause = "越界，24×24 探针足迹超出 64×64 物体" if outside else "不在步距 8 像素的扫描格点上"
            errors.append(f"positions 原文件第 {i+1} 行 {pair} {cause}。")
    for pair, indexes in rows.items():
        if len(indexes) > 1:
            errors.append(f"重复坐标 {pair}，原文件行号为 {[r+1 for r in indexes]}。")
    missing = [p for p in GRID if p not in rows]
    if missing:
        errors.append(f"缺少扫描位置 {missing}。请补充对应的实测帧与坐标或修正错误配对。")
    if errors:
        raise ValueError("\n".join(errors))
    return np.array([rows[p][0] for p in GRID], dtype=np.int64)


def canonical_arrays(m):
    return {"intensity": m.intensity, "probe": m.probe, "positions": m.positions,
            "shape": np.array(m.shape, dtype=np.int64), "illumination": m.illumination, "mask": m.mask}


def array_identities(arrays):
    identity = {}
    for name, a in sorted(arrays.items()):
        le = a.astype(a.dtype.newbyteorder("<"), copy=False)
        identity[name] = {"shape": list(le.shape), "dtype": le.dtype.str, "sha256": arrhash(le)}
    payload = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("ascii")
    return identity, hashlib.sha256(payload).hexdigest()


def read_public(path):
    with Path(path).open("rb") as f:
        magic = f.read(6)
        f.seek(0)
        if magic == b"\x93NUMPY":
            shape, _, _ = array_header(f)
            hint = "单帧强度无法用于本版扫描重建。" if shape in ((24,24),(1,24,24)) else ""
            raise ValueError(f"输入为独立 NPY，实际形状 {shape}。{hint}请提供含 36 帧 intensity、probe、positions 和 shape 的 NPZ。")
        with zipfile.ZipFile(f) as archive:
            headers, errors = inspect_headers(archive)
        f.seek(0)
        with np.load(f, allow_pickle=False) as src:
            if errors:
                # Report the physical hole even when a frame and its position are both absent.
                pos = headers.get("positions", {})
                shape = pos.get("shape", [])
                if (len(shape) == 2 and shape[1] == 2 and shape[0] <= 2*len(GRID)
                        and pos["kind"] in "iu"):
                    try:
                        coordinate_order(src["positions"])
                    except ValueError as exc:
                        errors.append(str(exc))
                raise ValueError("\n".join(errors))
            arrays = {k: src[k] for k in headers}
        f.seek(0)
        raw_hash = hashlib.file_digest(f, "sha256").hexdigest()
    if list(arrays["shape"]) != [64, 64]:
        raise ValueError(f"shape 实际值 {arrays['shape'].tolist()}，v0.1 需要 [64, 64]。")
    for name in ("probe", "intensity"):
        a = arrays[name]
        if not np.isfinite(a).all():
            raise ValueError(f"{name} 含非有限值，首个索引为 {np.argwhere(~np.isfinite(a))[0].tolist()}。")
    i = arrays["intensity"]
    if np.any(i < 0):
        raise ValueError(f"intensity 含负强度，首个索引为 {np.argwhere(i < 0)[0].tolist()}。请核查线性计数。")
    if not np.any(i):
        raise ValueError("intensity 的所有 36 帧均为零，相对测量残差无定义。请检查测量和计数标度。")
    if not np.any(arrays["probe"]):
        raise ValueError("probe 全零，请提供经独立标定的非零复探针。")
    order = coordinate_order(arrays["positions"])
    arrays["positions"] = arrays["positions"][order]
    arrays["intensity"] = arrays["intensity"][order]
    # This in-memory handoff reuses the original precision, illumination and optional-mask checks.
    with io.BytesIO() as normalized:
        np.savez(normalized, **arrays)
        normalized.seek(0)
        m = measurement(normalized)
    if not np.any(m.intensity):
        raise ValueError("intensity 转为求解要求的 float32 后全部为零，请检查计数单位。")
    identities, canonical_hash = array_identities(canonical_arrays(m))
    mapping = [{"canonical_frame_0": k, "scan_y_px": y, "scan_x_px": x,
                "source_row_0": int(order[k]), "source_row_1": int(order[k])+1} for k,(y,x) in enumerate(GRID)]
    audit = {"schema": "008-public-grid-v0.1", "file_sha256": raw_hash, "canonical_sha256": canonical_hash,
             "headers_on_disk": headers, "canonical_arrays": identities,
             "probe_identical_to_008_simulation": identities["probe"]["sha256"] == PROBE_008_SHA256,
             "probe_power_counts_per_unit_transmission": float(np.sum(abs(m.probe.astype(np.complex128))**2)),
             "unit_transmission_counts_in_008_simulator": 200000,
             "measured_counts_per_frame": m.intensity.sum(axis=(1,2), dtype=np.float64).tolist(),
             "source_rows_count_from": 1, "frame_indices_count_from": 0, "frame_mapping": mapping}
    return m, audit
