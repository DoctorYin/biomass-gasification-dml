"""Figures 4–6 from saved results."""

from pathlib import Path
import ast
import gc
import json
import string
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import MaxNLocator
from scipy.stats import gaussian_kde
from scipy.interpolate import make_interp_spline, RegularGridInterpolator
from IPython.display import display, Image

from matplotlib.patches import FancyBboxPatch
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / "results"
FIG = ROOT / "figures"
TEMPLATES = ROOT / "src/templates"


def style():
    plt.rcdefaults()
    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.size": 14,
            "mathtext.fontset": "custom",
            "mathtext.rm": "Times New Roman",
            "mathtext.it": "Times New Roman:italic",
            "mathtext.bf": "Times New Roman:bold",
            "axes.unicode_minus": False,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )


def density_values(xy):
    # 全部点拟合KDE，80×80网格插值用于颜色。
    gx = np.linspace(xy[0].min(), xy[0].max(), 80)
    gy = np.linspace(xy[1].min(), xy[1].max(), 80)
    xx, yy = np.meshgrid(gx, gy, indexing="ij")
    values = gaussian_kde(xy)(np.vstack([xx.ravel(), yy.ravel()])).reshape(80, 80)
    return RegularGridInterpolator((gx, gy), values)(xy.T)


def save_figure(fig, name):
    dest = FIG / name
    dest.mkdir(parents=True, exist_ok=True)
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(
            dest / f"{name}.{ext}", dpi=600, bbox_inches="tight", pad_inches=0.15, facecolor="white"
        )
    plt.close(fig)
    gc.collect()
    print("已保存", name, flush=True)


def draw(name, env):
    exec(compile((TEMPLATES / name).read_text(), name, "exec"), env)


def fig4():
    plt.rcdefaults()
    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.size": 14,
            "axes.unicode_minus": False,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )
    kept = pd.read_csv(RESULT / "05_robustness/retained_ate.csv")
    scores = pd.read_csv(RESULT / "05_robustness/scores.csv")
    env = dict(globals(), Bootstrap_df=kept, Refutation_df=scores.copy())
    draw("Fig4.py", env)
    for label in env["ax"].get_yticklabels():
        label.set_fontfamily(["Times New Roman", "DejaVu Serif"])
    save_figure(env["fig"], "Fig4")


def fig5():
    style()
    env = dict(globals(), CATE_df=pd.read_csv(RESULT / "06_CATE/cate_curves.csv"))
    draw("Fig5.py", env)
    save_figure(env["fig"], "Fig5")


def fig6():
    style()
    kept = pd.read_csv(RESULT / "07_counterfactual/retained_scenarios.csv")
    env = dict(globals(), cf_all_df=kept)
    draw("Fig6_helpers.py", env)
    draw("Fig6_layout.py", env)
    for ax, outcome in zip(env["axes"], env["outcome_cols"] * 3):
        bottom, top = ax.get_ylim()
        ax.set_ylim(max(0, bottom), min(100, top) if outcome != "LHV" else top)
    lines = []
    for i, ax in enumerate(env["axes"]):
        line = ax.lines[0]
        lines.append(
            pd.DataFrame(
                {
                    "Treatment": env["treatment_cols"][i // 5],
                    "Outcome": env["outcome_cols"][i % 5],
                    "Intervention_Value": line.get_xdata(),
                    "Displayed_mean_curve": line.get_ydata(),
                }
            )
        )
    pd.concat(lines, ignore_index=True).to_csv(
        RESULT / "07_counterfactual/plotted_means.csv",
        index=False,
        encoding="utf-8-sig",
        float_format="%.17g",
    )
    save_figure(env["fig"], "Fig6")
