from pathlib import Path
import ast
import gc
import json
import math
import re
import string
import sys
import time
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch, FancyBboxPatch
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from matplotlib.gridspec import GridSpec
from mpl_toolkits.axes_grid1 import make_axes_locatable
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from scipy.stats import gaussian_kde
from scipy.interpolate import make_interp_spline
from scipy.interpolate import RegularGridInterpolator
from adjustText import adjust_text

ROOT = Path(__file__).resolve().parents[1]
TEMPLATES = ROOT / "src/templates"
DEST = ROOT / "figures"
DEST.mkdir(exist_ok=True)
XCOL = ["C", "H", "O", "N", "S", "Mois", "Ash", "VM", "FC", "Temp", "ER", "S/B", "Time", "P", "Size"]
YCOL = ["LHV", "H2", "CO", "CO2", "CH4"]
TREATMENTS = ["Temp", "ER", "S/B"]
MAIN = dict(zip(YCOL, ["KNN", "KNN", "XGBoost", "XGBoost", "XGBoost"]))
UNITS = {
    **dict.fromkeys(XCOL[:9], "wt.%"),
    "Temp": "°C",
    "ER": "−",
    "S/B": "−",
    "Time": "min",
    "P": "kPa",
    "Size": "mm",
    "LHV": "MJ/kg",
    **dict.fromkeys(YCOL[1:], "vol.%"),
}
LABEL = {"H2": r"H$_2$", "CO2": r"CO$_2$", "CH4": r"CH$_4$"}
DATA = pd.read_pickle(ROOT / "work/completed_analysis_data.pkl")
S = ROOT / "results/02_dual_shap"
SHAP_S = ROOT / "results/02_shap"
# 普通SHAP正文和附录使用作者确认的统一120版本；双模型SHAP仍从S读取。
IMP = pd.read_csv(SHAP_S / "importance.csv")
POINTS = pd.read_csv(SHAP_S / "points.csv")
CURVES = pd.read_csv(SHAP_S / "curves.csv")
SCHEMA = []


def style():
    plt.rcdefaults()
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman"],
            "mathtext.fontset": "custom",
            "mathtext.rm": "Times New Roman",
            "mathtext.it": "Times New Roman:italic",
            "mathtext.bf": "Times New Roman:bold",
            "axes.unicode_minus": False,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )


def save(fig, name, tables=None, tight=True, pad=0.05, dpi=400):
    p = DEST / name
    p.mkdir(exist_ok=True)
    fig.canvas.draw()
    # Original unequal spans, marginals and inset pies are intentional geometry.
    geometry = [
        {
            "axis": i,
            "bounds": list(ax.get_position().bounds),
            "xlabel": ax.get_xlabel(),
            "ylabel": ax.get_ylabel(),
        }
        for i, ax in enumerate(fig.axes)
    ]
    data_folder = ROOT / "results/plot_data" / name
    data_folder.mkdir(parents=True, exist_ok=True)
    (data_folder / "layout.json").write_text(json.dumps(geometry, ensure_ascii=False, indent=2))
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(
            p / f"{name}.{ext}",
            dpi=dpi,
            bbox_inches="tight" if tight else None,
            pad_inches=pad,
            facecolor="white",
        )
    for key, df in (tables or {}).items():
        df.to_csv(data_folder / f"{key}.csv", index=False, encoding="utf-8-sig")
    SCHEMA.append(
        {"Figure": name, "Axes": len(fig.axes), "Source": "saved phase-1 results; original layout"}
    )
    plt.close(fig)
    gc.collect()
    print(f"完成 {name}", flush=True)


def fig_s6():
    style()
    env = dict(globals())
    src = (TEMPLATES / "FigS6.py").read_text()
    exec(compile(src, "original_figS6", "exec"), env)
    save(env["fig"], "FigS6", {"plot_data": DATA[["row_id"] + XCOL + YCOL]})


def fig2():
    style()
    sns.set_theme(style="ticks", font="Times New Roman")
    plt.rcParams.update({"svg.fonttype": "none", "pdf.fonttype": 42})
    m = pd.read_csv(ROOT / "results/01_prediction/metrics.csv")
    p = pd.read_csv(ROOT / "results/01_prediction/predictions_all.csv")
    names = ["AdaBoost", "XGBoost", "GBM", "SVM", "RF", "MLP", "KNN", "LightGBM"]
    # Plot-area locations measured from the manuscript image (2715 × 4288),
    # preserving the original different heights of bars and square scatters.
    fw, fh = 2715.0, 4288.0
    fig = plt.figure(figsize=(22, 22 * fh / fw))
    bar_y = [(144, 854), (992, 1701), (1839, 2548), (2669, 3379), (3508, 4218)]
    scatter_y = [(204, 795), (1029, 1620), (1915, 2506), (2754, 3345), (3581, 4172)]
    axes = []
    for (bt, bb), (st, sb) in zip(bar_y, scatter_y):
        axes.append(
            (
                fig.add_axes([130 / fw, 1 - bb / fh, 1654 / fw, (bb - bt) / fh]),
                fig.add_axes([1921 / fw, 1 - sb / fh, 591 / fw, (sb - st) / fh]),
            )
        )
    for i, y in enumerate(YCOL):
        ax, sc = axes[i]
        sub = m[m.Target.eq(y)].set_index(["Split", "Model"])
        x = np.arange(8)
        w = 0.19
        colors = ["#84C6BD", "#CEEFEF", "#F7AD9C", "#FFCEA5"]
        if y == "H2":
            colors[3] = "#D6F7EF"
        if y in ["CO2", "CH4"]:
            colors[1] = "#CEEFCE"
        for off, (split, metric, label), color in zip(
            [-1.5, -0.5, 0.5, 1.5],
            [
                ("train", "R2", "Train R²"),
                ("test", "R2", "Test R²"),
                ("train", "RMSE", "Train RMSE"),
                ("test", "RMSE", "Test RMSE"),
            ],
            colors,
        ):
            vals = [sub.loc[(split, n), metric] for n in names]
            ax.bar(x + off * w, vals, w, color=color, edgecolor="#8a8a8a", linewidth=0.55, label=label)
        ax.set_ylabel("Value", fontsize=26, fontweight="bold")
        ax.set_xticks(x, names, fontsize=24, fontweight="bold")
        lo = min(0, float(sub[["R2", "RMSE"]].min().min()))
        hi = float(sub.loc[[k for k in sub.index if k[0] != "oof_train"], ["R2", "RMSE"]].max().max())
        ax.set_ylim(lo - (0.02 * hi if lo < 0 else 0), hi * 1.18)
        ax.legend(
            loc="upper right",
            ncol=4,
            prop={"size": 23, "weight": "bold"},
            frameon=False,
            columnspacing=0.3,
            handletextpad=0.2,
        )
        ax.tick_params(direction="in", labelsize=24)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=8))
        ax.text(
            -0.07, 1.02, f"({chr(97 + 2 * i)})", transform=ax.transAxes, fontsize=28, fontweight="bold"
        )
        q = p[p.Target.eq(y) & p.Model.eq(MAIN[y])]
        for split, color, alpha in [("train", "#67AED0", 0.55), ("test", "#002F3E", 0.95)]:
            z = q[q.Split.eq(split)]
            sc.scatter(
                z.Observed,
                z.Prediction,
                s=70,
                color=color,
                alpha=alpha,
                edgecolors="white",
                linewidths=0.3,
                label=f"{split.title()} set",
            )
        low = min(q.Observed.min(), q.Prediction.min())
        high = max(q.Observed.max(), q.Prediction.max())
        margin = (high - low) * 0.08
        limits = (low - margin, high + margin)
        sc.plot(limits, limits, color="gray", ls="--", lw=1.0)
        sc.set(xlim=limits, ylim=limits)
        sc.set_aspect("equal", adjustable="box")
        disp = LABEL.get(y, y)
        sc.set_xlabel(f"Actual {disp} ({UNITS[y]})", fontsize=25, fontweight="bold")
        sc.set_ylabel(f"Predicted {disp} ({UNITS[y]})", fontsize=25, fontweight="bold")
        vals = [
            sub.loc[(sp, MAIN[y]), met]
            for sp, met in [("train", "R2"), ("train", "RMSE"), ("test", "R2"), ("test", "RMSE")]
        ]
        txt = "\n".join(
            f"{label} = {v:.3f}"
            for label, v in zip(["Train R²", "Train RMSE", "Test R²", "Test RMSE"], vals)
        )
        sc.text(0.04, 0.96, txt, transform=sc.transAxes, va="top", fontsize=24, fontweight="bold")
        sc.legend(loc="lower right", frameon=False, prop={"size": 23, "weight": "bold"})
        sc.tick_params(direction="in", labelsize=24)
        sc.xaxis.set_major_locator(MaxNLocator(nbins=4))
        sc.yaxis.set_major_locator(MaxNLocator(nbins=4))
        st, sb = scatter_y[i]
        hx = fig.add_axes([1921 / fw, 1 - st / fh + 0.002, 591 / fw, 118 / fh], sharex=sc)
        hy = fig.add_axes([2512 / fw + 0.002, 1 - sb / fh, 118 / fw, 591 / fh], sharey=sc)
        sns.histplot(
            x=q.Observed,
            bins=20,
            kde=True,
            ax=hx,
            color="#A9D1E4",
            edgecolor="#5C7080",
            linewidth=0.4,
            alpha=0.65,
        )
        sns.histplot(
            y=q.Prediction,
            bins=20,
            kde=True,
            ax=hy,
            color="#A9D1E4",
            edgecolor="#5C7080",
            linewidth=0.4,
            alpha=0.65,
        )
        for h in [hx, hy]:
            h.set(xlabel="", ylabel="")
            h.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
            for sp in h.spines.values():
                sp.set_visible(False)
            for line in h.lines:
                line.set_color("#425E70")
                line.set_linewidth(0.9)
        hx.text(
            -0.09, 0.6, f"({chr(98 + 2 * i)})", transform=hx.transAxes, fontsize=28, fontweight="bold"
        )
        for a in [ax, sc]:
            for tick in a.get_xticklabels() + a.get_yticklabels():
                tick.set_fontweight("bold")
            for spine in a.spines.values():
                spine.set_visible(True)
                spine.set_linewidth(1.1)
                spine.set_edgecolor("black")
    save(
        fig,
        "Fig2",
        {
            "metrics": m[m.Split.isin(["train", "test"])],
            "scatter_data": p[p.apply(lambda r: r.Model == MAIN[r.Target], axis=1)],
        },
        tight=False,
    )


def matrices(y, subset):
    q = POINTS[POINTS.Target.eq(y) & POINTS.Subset.eq(subset)]
    ids = q.row_id.drop_duplicates().to_numpy()
    values = q.pivot(index="row_id", columns="Feature", values="Value").loc[ids, XCOL]
    shap = q.pivot(index="row_id", columns="Feature", values="SHAP").loc[ids, XCOL]
    return values, shap.to_numpy(), ids


def saved_gam(y, subset, feature):
    q = CURVES[CURVES.Target.eq(y) & CURVES.Subset.eq(subset) & CURVES.Feature.eq(feature)].sort_values(
        "Value"
    )
    return tuple(q[c].to_numpy() for c in ["Value", "Fit", "CI_low", "CI_high"])


def fig3():
    style()
    names = [
        "display_feature_name",
        "display_feature_name_with_unit",
        "display_target_name",
        "get_feature_group",
        "index_to_panel_letter",
        "add_panel_label_outside",
        "find_zero_crossings",
        "find_local_extrema",
        "shade_positive_negative",
    ]
    env = template_environment("Fig3_helpers.py")
    env["SHAP_RESULTS"] = {}
    for y in YCOL:
        x, sv, ids = matrices(y, "Main")
        env["SHAP_RESULTS"][y] = {
            "shap_values": sv,
            "X_explain_raw": x,
            "original_indices": ids,
            "model_name": MAIN[y],
        }
    imp = IMP[IMP.Subset.eq("Main")].copy().rename(columns={"Importance_pct": "Importance_percent"})
    imp["Group"] = imp.Feature.map(env["get_feature_group"])
    imp["Importance_rank"] = (
        imp.groupby("Target").Mean_abs_SHAP.rank(method="first", ascending=False).astype(int)
    )
    env["importance_df"] = imp

    def curve(x, y, grid_number=200):
        return (*saved_gam(env["target"], "Main", env["feature"]), "saved GAM")

    env["gam_curve"] = curve
    block = (TEMPLATES / "Fig3_layout.py").read_text()
    # Correct the pressure unit while inheriting the original label function.
    old_display = env["display_feature_name_with_unit"]
    env["display_feature_name_with_unit"] = lambda f: "P (kPa)" if f == "P" else old_display(f)
    exec(compile(block, "original_fig3_plot", "exec"), env)
    fig = env["fig"]
    fig.canvas.draw()
    for axes_group, label in env["panel_label_groups"]:
        env["add_panel_label_outside"](fig, axes_group, label, x_offset=0.007, y_offset=0.003)
    save(
        fig,
        "Fig3",
        {
            "importance": imp,
            "points": POINTS[POINTS.Subset.eq("Main")],
            "curves": CURVES[CURVES.Subset.eq("Main")],
        },
        tight=False,
        dpi=600,
    )


def si_figure(y):
    style()
    env = template_environment("SI_helpers.py")
    x, sv, _ = matrices(y, "SI")
    f = env["plot_single_dependence_figure"](x, sv, y, "unused")
    n = YCOL.index(y) + 1
    save(
        f,
        f"FigS{n}",
        {
            "points": POINTS[POINTS.Target.eq(y) & POINTS.Subset.eq("SI")],
            "curves": CURVES[CURVES.Target.eq(y) & CURVES.Subset.eq("SI")],
        },
    )


def fig_s7():
    style()
    functions = [
        "get_group",
        "ceil_to_step",
        "calculate_axis_limits",
        "adjust_panel_labels",
        "draw_one_panel",
        "build_feature_legend_handles",
    ]
    env = template_environment("FigS7_helpers.py")
    env["HAS_ADJUST_TEXT"] = True
    # Original helper may omit an iteration bound; this concerns label layout only.
    env["adjust_panel_labels"] = lambda **kwargs: None
    d = pd.read_csv(S / "dual_importance.csv")
    p = pd.read_csv(S / "dual_primary.csv")
    pairs = {}
    for t in TREATMENTS:
        for y in YCOL:
            q = (
                d[d.Treatment.eq(t) & d.Outcome.eq(y)]
                .copy()
                .rename(
                    columns={
                        "Feature": "Variable",
                        "SHAP_T_pct": "SHAP_Percent_Treatment",
                        "SHAP_Y_pct": "SHAP_Percent_Outcome",
                    }
                )
            )
            primary = p[p.Treatment.eq(t) & p.Outcome.eq(y)].Primary_Candidate.iloc[0]
            q["Variable_Group"] = q.Variable.map(env["get_group"])
            q["Primary_Selected"] = q.Variable.eq(primary)
            pairs[t, y] = q
    xx, yy = env["calculate_axis_limits"](pairs)
    fig = env["plot_all_panels"](pairs, xx, yy)
    for ax in fig.axes:
        for label in ax.texts:
            if getattr(label, "arrow_patch", None) is not None:
                label.arrow_patch.set_visible(False)
    save(fig, "FigS7", {"plot_data": pd.concat(pairs.values(), ignore_index=True)}, tight=True, dpi=600)


def template_environment(name):
    env = dict(globals())
    exec(compile((TEMPLATES / name).read_text(), name, "exec"), env)
    return env
