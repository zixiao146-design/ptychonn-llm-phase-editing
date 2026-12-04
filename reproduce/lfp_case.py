"""Draw the two registered profiles and the measured diffraction for LFP frame 2559."""
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator
import numpy as np


REGIONS = ("Interface", "Local variation")
METHODS = ("Reference", "zero", "Adam", "rule", "M0", "M2")
STYLES = (
    ("#182b35", "-", "o"), ("#687780", "--", "s"),
    ("#007970", "-", "D"), ("#b85916", "--", "^"),
    ("#854184", "-.", "v"), ("#325da7", ":", "x"),
)


def figure_language():
    available = {font.name for font in font_manager.fontManager.ttflist}
    for name in ("Noto Sans CJK SC", "PingFang SC", "STHeiti", "Heiti TC", "Hiragino Sans GB",
                 "Microsoft YaHei", "WenQuanYi Zen Hei", "Arial Unicode MS"):
        if name in available:
            return name, True
    return "DejaVu Sans", False


def finish(fig, axes, out, name, require_matplotlib_panel_alignment=None):
    fig.canvas.draw()
    grid = np.atleast_2d(axes)
    for i, row in enumerate(grid):
        for j, ax in enumerate(row):
            box = ax.get_window_extent()
            same_row, same_col = grid[i,0].get_window_extent(), grid[0,j].get_window_extent()
            np.testing.assert_allclose([box.y0, box.height, box.x0, box.width],
                                       [same_row.y0, same_row.height, same_col.x0, same_col.width],
                                       atol=.5, rtol=0)
    if require_matplotlib_panel_alignment is not None:
        require_matplotlib_panel_alignment(fig, axes, name)
    stem = Path(out) / name
    fig.savefig(stem.with_suffix(".pdf"), facecolor="white")
    fig.savefig(stem.with_suffix(".svg"), facecolor="white")
    fig.savefig(stem.with_suffix(".png"), dpi=600, facecolor="white")
    plt.close(fig)


def draw_profiles(profiles, out, audit=None):
    """Values are in radians relative to the circular mean at offsets −7, −6, −5."""
    font, zh = figure_language()
    labels = ("LSQML 参考", "冻结基座", "Adam", "固定规则", "无卡 M0", "有卡 M2") if zh else (
        "LSQML reference", "Frozen", "Adam", "Fixed rule", "M0 (no cards)", "M2 (cards)")
    titles = ("白线  ·  界面", "黄线  ·  局部变化") if zh else ("White line · interface", "Yellow line · local variation")
    with mpl.rc_context({"font.family": font, "font.size": 10, "pdf.fonttype": 42, "svg.fonttype": "none",
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#88999b", "axes.linewidth": .65}):
        fig, axes = plt.subplots(1, 2, figsize=(7.03, 2.50), sharex=True, sharey=True)
        fig.subplots_adjust(left=.103, right=.985, top=.86, bottom=.32, wspace=.16)
        for ax, region, title in zip(axes, REGIONS, titles):
            ax.set_title(title, fontsize=11, pad=5)
            for lo in (-7, 5):
                ax.axvspan(lo-.25, lo+2.25, color="#e7edea", zorder=0)
            ax.axhline(0, color="#849492", linewidth=.7, zorder=1)
            for k, (name, label, (color, style, marker)) in enumerate(zip(METHODS, labels, STYLES)):
                values = profiles[region, name]
                if len(values) != 17 or not np.isfinite(values).all():
                    raise ValueError(f"Invalid profile: {region} / {name}")
                ax.plot(range(-8, 9), values, color=color, linestyle=style,
                        marker=marker, markevery=(k % 4, 4), markersize=3.4,
                        markerfacecolor="white" if k else color, markeredgewidth=.8,
                        linewidth=1.65 if k == 0 else 1.15, zorder=5 if k == 0 else 3,
                        label=label)
            ax.set_xlim(-8.3, 8.3)
            ax.set_xticks([-8, -4, 0, 4, 8])
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.tick_params(length=3, pad=3, labelsize=9)
            ax.set_xlabel("距剖面中心（像素）" if zh else "Offset from centre (pixel)", labelpad=2)
        axes[0].set_ylabel("相对相位（rad）" if zh else "Relative phase (rad)", labelpad=2)
        fig.legend(*axes[0].get_legend_handles_labels(), ncol=6, frameon=False,
                   loc="lower center", bbox_to_anchor=(.5,.005), fontsize=8.6,
                   columnspacing=1.0, handletextpad=.4, handlelength=1.7)
        finish(fig, axes, out, "figure3b", audit)


def draw_diffraction(planes, out, audit=None):
    """Five panels per base, common limits, nearest-neighbour detector pixels."""
    font, zh = figure_language()
    titles = ("实测强度", "参考正演", "Adam 正演", "预测减实测", "换参考振幅后") if zh else (
        "Measured", "LSQML", "Adam", "Full residual", "Ref. amp. residual")
    labels = ("基座一", "基座二") if zh else ("Base 1", "Base 2")
    vmax = max(float(im.max()) for row in planes for im in row[:3])
    limit = max(float(np.abs(im).max()) for row in planes for im in row[3:])
    with mpl.rc_context({"font.family": font, "font.size": 9, "pdf.fonttype": 42, "svg.fonttype": "none"}):
        fig, axes = plt.subplots(2, 5, figsize=(7.03, 2.67))
        fig.subplots_adjust(left=.081, right=.843, top=.88, bottom=.045, wspace=.06, hspace=.09)
        for i, row in enumerate(planes):
            axes[i, 0].set_ylabel(labels[i], fontsize=10)
            for j, (ax, array) in enumerate(zip(axes[i], row)):
                ax.imshow(array, cmap="viridis" if j < 3 else "RdBu_r",
                          vmin=0 if j < 3 else -limit, vmax=vmax if j < 3 else limit,
                          interpolation="nearest")
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_visible(False)
                if i == 0:
                    ax.set_title(titles[j], fontsize=9.2, pad=3)
        for col, bottom, bounds, title in (
                (0,.56,(0,vmax), "强度占比" if zh else "Intensity"),
                (3,.12,(-limit,limit), "有符号残差" if zh else "Residual")):
            bar = fig.colorbar(axes[0,col].images[0], cax=fig.add_axes([.860,bottom,.012,.23]))
            ticks = [bounds[0], (bounds[0]+bounds[1])/2, bounds[1]]
            bar.set_ticks(ticks, labels=[f"{x:.4f}" for x in ticks])
            bar.ax.tick_params(labelsize=7.6, length=2, pad=2)
            bar.ax.set_title(title, fontsize=8.2, loc="left", pad=5)
        finish(fig, axes, out, "figure4", audit)
