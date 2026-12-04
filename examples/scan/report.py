"""Make a standalone, offline report only from this run's public products."""
import base64
import csv
from html import escape
import json
from pathlib import Path
import sys

E = lambda value: escape(str(value), quote=True)


def data_url(path, mime):
    return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def read_json(d, name):
    return json.loads((d/name).read_text(encoding="utf-8"))


def build(d):
    audit = read_json(d, "input_audit.json")
    config = read_json(d, "run_config.json")
    diag = read_json(d, "diagnostics.json")
    receipt = read_json(d, "run_receipt.json")
    name = E(audit["sample_name"])
    rows = "".join(f"<tr><td>{seed}</td><td>{e:.6%}</td><td>{o:+.6f}</td></tr>"
                   for seed,e,o in zip(diag["initializations"],diag["intensity_rel"],diag["alignment_phase_rad"],strict=True))
    conditions = "".join("<li>"+E(s)+"</li>" for s in audit["conditions"])
    with (d/"per_sweep.csv").open(newline="") as f:
        traces = list(csv.DictReader(f))
    sweep_rows = "".join("<tr><td>"+str(i+1)+"</td><td>"+("顺序 rPIE" if i<12 else "批量加速")+"</td>"+
                         "".join(f"<td>{float(traces[j*24+i]['preupdate_amplitude_residual']):.6f}</td>"
                                 for j in range(3))+"</tr>" for i in range(24))
    mapping = "".join(f"<tr><td>{r['canonical_frame_0']}</td><td>{r['scan_y_px']}</td>"
                      f"<td>{r['scan_x_px']}</td><td>{r['source_row_1']}</td></tr>" for r in audit["frame_mapping"])
    image1 = data_url(d/"reconstruction.png", "image/png")
    image2 = data_url(d/"diffraction_36_frames.png", "image/png")
    downloads = []
    for fn, label in [
        ("arrays.npz","全部重建与检测器数组"),("normalized_input.npz","按坐标排序的公开测量"),
        ("per_sweep.csv","逐扫记录（72 行）"),("per_frame.csv","逐帧记录（108 行）"),
        ("frame_mapping.csv","原文件行号对应表"),("input_audit.json","输入检查与声明"),
        ("diagnostics.json","最终诊断"),("run_config.json","参数、版本与命令"),("run_receipt.json","求解过程与 FFT 账本")]:
        uri = data_url(d/fn, "application/octet-stream")
        downloads.append(f'<li><a download="{fn}" href="{uri}">{label}</a> <code>{fn}</code></li>')
    images = lambda title,src,alt: f'<figure><img src="{src}" alt="{alt}"><figcaption>{title}</figcaption></figure>'
    declared = "采集方已声明采用 008 约定" if audit["conventions_declared"] else "未收到采集方声明，以下解释以 008 约定成立为前提"
    probe_scope = ("本次复探针数组与 008 模拟使用的复探针逐元素一致。" if audit["probe_identical_to_008_simulation"]
                   else "本次复探针与 008 模拟探针不同。输入形状满足要求，原模拟验证的精度不能直接移用于这个探针。")
    totals = audit["measured_counts_per_frame"]
    seeds = "、".join(map(str,diag["initializations"]))
    versions = " · ".join(E(k)+" "+E(v) for k,v in config["versions"].items())
    html = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>{name}｜扫描衍射重建</title>
<style>
*{{box-sizing:border-box}}body{{margin:auto;max-width:1040px;padding:32px 24px 72px;font:16px/1.65 system-ui,sans-serif;color:#19303d;background:#fff}}
h1{{font-size:clamp(26px,4vw,42px);line-height:1.2}}h2{{margin-top:38px;border-bottom:1px solid #beced2;padding-bottom:.3em;font-size:24px}}
small,figcaption{{color:#405862}}code,pre{{font-family:ui-monospace,monospace;overflow-wrap:anywhere}}pre{{white-space:pre-wrap;background:#eff4f5;padding:12px}}
table{{border-collapse:collapse;max-width:100%;font-variant-numeric:tabular-nums}}th,td{{padding:5px 14px;border-bottom:1px solid #d2dfe0;text-align:right}}th:first-child,td:first-child{{text-align:left}}
figure{{margin:1.2em 0}}img{{display:block;width:100%;height:auto}}a{{color:#005c78}}details{{margin:16px 0}}summary{{cursor:pointer;font-weight:600}}ul{{padding-left:24px}}
</style></head><body><main><header><small>扫描衍射重建 · v{E(config['version'])}</small><h1>{name}</h1>
<p>输入 <code>{E(audit['source_filename'])}</code>。36 帧配对测量，三个固定初值各完成 24 扫。下图固定展示初值 {diag['initializations'][0]}。</p></header>
<h2>测量吻合度</h2>
<p>将每个最终复场重新传播到全部 36 个位置。表中相对强度残差为 ‖预测强度 − 测量强度‖₂ / ‖测量强度‖₂。它反映已知探针下复场解释这些帧的程度。</p>
<table><thead><tr><th>初值种子</th><th>36 帧相对强度残差</th><th>对齐至首初值的相位 / rad</th></tr></thead><tbody>{rows}</tbody></table>
{images("每列图块从左到右按扫描 x、每行从上到下按扫描 y 排列，轴标为探针左上角的物体像素坐标。每块保留 24×24 个探测器像素。观测与预测共用 ln(1+计数) 色标；右图为线性有符号残差，红色表示预测偏高。",image2,"按物理坐标排列的36帧观测、最终预测和预测减观测")}
<h2>复场与初值间一致性</h2>
<p>在照明 ≥ 峰值 8% 的 {diag['mask_pixels']} 个像素上，将三个复场各乘一个全局单位相因子，与首初值对齐。对齐后的复场 RMS 离散为 <strong>{diag['complex_rms_over_mask']:.6f}</strong> 场单位，相位 RMS 离散为 <strong>{diag['phase_rms_over_mask_rad']:.6f} rad</strong>。它们描述解对初值的敏感性。即使三次收敛一致，共同的探针或测量系统偏差仍可保留。</p>
{images("上排为首初值的振幅、包裹相位和照明掩膜。下排为三初值的振幅标准差、相对圆周均值的相位 RMS、相对复场均值的复 RMS。灰色表示掩膜外。",image1,"振幅、相位、有效照明与三个初值的离散图")}
<details><summary>查看三个初值的逐扫振幅残差</summary><p>每扫累积幅值误差平方并以总观测强度归一后开根。顺序段的帧来自各帧更新前的对象状态。</p>
<table><tr><th>扫号</th><th>更新</th>{''.join('<th>'+str(s)+'</th>' for s in diag['initializations'])}</tr>{sweep_rows}</table></details>
<h2>输入条件与出处</h2>
<p>{declared}。数组已通过 64×64 物体、24×24 非零复探针、完整 6×6 整数位置和 36 帧有限非负强度检查。探针功率 ∑|P|² = {audit['probe_power_counts_per_unit_transmission']:.3f}，表示该计数约定下单位透射的期望帧总量。样品实测每帧总量为 {min(totals):g} 至 {max(totals):g}，受物体透射影响。曝光时间与探测器增益须由采集方独立标定。</p>
<ul>{conditions}</ul><p>{probe_scope} 本版本的定量验证来自理想远场、已知探针的泊松模拟测量。复场的绝对全局相位无法由这些强度唯一确定。</p>
<p>输入原文件 SHA-256<br><code>{E(audit['file_sha256'])}</code><br>规范化数组 SHA-256<br><code>{E(audit['canonical_sha256'])}</code></p>
<details><summary>36 个物理位置对应的原文件行号</summary><table><tr><th>规范帧号（0 起）</th><th>y / px</th><th>x / px</th><th>原文件行号（1 起）</th></tr>{mapping}</table></details>
<h2>导出与复现</h2><p>下列文件已嵌入本页，可离线保存。相位单位为 rad，强度残差沿用线性计数。若某帧总强度为零，逐帧 CSV 的相对残差留空，有符号残差数组仍完整保留。</p><ul>{''.join(downloads)}</ul>
<p>固定 12 扫 rPIE（步长 2.05，α=0.2）后接 12 扫批量加速（步长 1.95，动量 0.72），切换时动量清零。初值 {seeds}，CPU 单线程 FFT。求解与最终预测共计帧级正向 {receipt['scipy_fft_frames']['forward']}、伴随 {receipt['scipy_fft_frames']['adjoint']} 次。</p>
<p>{E(config['platform'])} · Python {E(config['python'].split()[0])}<br>{versions}</p>
<p>在本机使用另一输出目录复现</p><pre>{E(config['fresh_output_replay_command'])}</pre></main></body></html>"""
    (d/"report.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    build(Path(sys.argv[1]))
