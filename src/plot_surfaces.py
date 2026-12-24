"""Four-panel response contours from frozen predictive models; no model fitting."""

from pathlib import Path
import sys, json
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures/Fig7"
OUT.mkdir(parents=True, exist_ok=True)
d = pd.read_csv(ROOT / "results/11_surfaces/surfaces.csv")
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Times New Roman",
        "mathtext.it": "Times New Roman:italic",
        "mathtext.bf": "Times New Roman:bold",
        "mathtext.fallback": None,
        "font.size": 8.5,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.linewidth": 0.7,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.facecolor": "white",
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)
fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.6))
fig.subplots_adjust(left=0.095, right=0.965, bottom=0.23, top=0.92, wspace=0.30, hspace=0.45)
metrics = ["H2", "LHV"]
titles = {"H2": r"H$_2$", "LHV": "LHV"}
norms = {
    y: Normalize(
        np.floor(d.loc[d.Outcome.eq(y), "Mean_prediction"].min() * 2) / 2,
        np.ceil(d.loc[d.Outcome.eq(y), "Mean_prediction"].max() * 2) / 2,
    )
    for y in metrics
}
cm = matplotlib.colormaps["viridis"]
for r, second in enumerate(["ER", "S/B"]):
    for c, y in enumerate(metrics):
        ax = axes[r, c]
        letter = "abcd"[r * 2 + c]
        ax.set_gid(letter)
        f = d[d.Outcome.eq(y) & d.Second_variable.eq(second)]
        p = f.pivot(index="Second_value", columns="Temp_C", values="Mean_prediction")
        x = p.columns.to_numpy()
        yy = p.index.to_numpy()
        z = p.to_numpy()
        assert np.all(np.diff(x) > 0) and np.all(np.diff(yy) > 0) and np.isfinite(z).all()
        norm = norms[y]
        levels = np.linspace(norm.vmin, norm.vmax, 25)
        ax.contourf(x, yy, z, levels=levels, cmap=cm, norm=norm)
        label_specs = {
            "a": [
                (23.5, (720, 0.36)),
                (24.0, (770, 0.36)),
                (24.5, (850, 0.36)),
                (25.0, (800, 0.27)),
                (25.5, (950, 0.27)),
            ],
            "b": [(7.2, (730, 0.37)), (7.4, (890, 0.32)), (7.6, (970, 0.24)), (7.8, (970, 0.12))],
            "c": [
                (24.0, (690, 2.0)),
                (24.5, (750, 2.0)),
                (25.0, (800, 2.0)),
                (25.5, (850, 2.15)),
                (26.0, (1025, 2.25)),
            ],
            "d": [(7.5, (770, 0.75)), (7.6, (730, 2.0))],
        }
        specs = label_specs[letter]
        cs = ax.contour(
            x, yy, z, levels=[v for v, _ in specs], colors="#263442", linewidths=0.45, alpha=0.8
        )
        for level, position in specs:
            if letter == "d" and level == 7.5:
                continue  # The short closed contour is read against the shared colour scale.
            labels = ax.clabel(
                cs,
                levels=[level],
                manual=[position],
                inline=True,
                inline_spacing=7,
                fontsize=7.5,
                fmt="%.1f",
                colors="#13232E",
            )
            for label in labels:
                label.set_rotation(0)
                label.set_rotation_mode("anchor")
        low, high = (0.1, 0.2) if second == "ER" else (2.0, 2.5)
        # Candidate bounds inferred from the saved one-variable and paired response results.
        ax.add_patch(
            Rectangle(
                (900, low),
                100,
                high - low,
                fill=False,
                edgecolor="#D33B73",
                linewidth=1.35,
                linestyle=(0, (4, 2)),
                zorder=6,
                clip_on=False,
            )
        )
        ax.text(
            -0.12,
            1.04,
            f"({letter})",
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontweight="bold",
            fontsize=10,
        )
        ax.set_title(titles[y], fontsize=10, pad=8)
        ax.set_xlabel("Temperature (°C)")
        ax.set_ylabel("ER" if second == "ER" else "S/B (kg/kg)")
        ax.set_xlim(650, 1050)
        ax.set_ylim(yy[0], yy[-1])
        ax.set_xticks([650, 750, 850, 950, 1050])
        if second == "ER":
            ax.set_yticks([0.1, 0.2, 0.3, 0.4])
            ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        else:
            ax.set_yticks([0, 0.5, 1, 1.5, 2, 2.5])
        ax.tick_params(direction="out", length=3, width=0.7)
for c, y in enumerate(metrics):
    pos = axes[1, c].get_position()
    ca = fig.add_axes([pos.x0, 0.105, pos.width, 0.018], label=f"<colorbar_{y}>")
    cb = fig.colorbar(
        matplotlib.cm.ScalarMappable(norm=norms[y], cmap=cm), cax=ca, orientation="horizontal"
    )
    cb.set_label(
        r"Mean predicted H$_2$ (vol.%)" if y == "H2" else "Mean predicted LHV (MJ/kg)", labelpad=4
    )
    cb.ax.tick_params(length=2.5, labelsize=8)
    cb.outline.set_linewidth(0.5)
fig.legend(
    handles=[
        Line2D([0], [0], color="#D33B73", lw=1.35, ls=(0, (4, 2)), label="Candidate operating ranges")
    ],
    loc="lower center",
    bbox_to_anchor=(0.5, 0.009),
    frameon=False,
    fontsize=8,
)
fig.canvas.draw()
# Verify actual parenthesized panel labels use equal offsets in points.
label_offsets = []
for ax in axes.ravel():
    t = next(t for t in ax.texts if t.get_text().startswith("("))
    xy = t.get_transform().transform(t.get_position())
    corner = ax.transAxes.transform((0, 1))
    label_offsets.append((xy - corner) * 72 / fig.dpi)
assert np.max(np.ptp(np.array(label_offsets), axis=0)) < 1.5
fig.savefig(OUT / "Fig7.pdf")
fig.savefig(OUT / "Fig7.svg")
fig.savefig(OUT / "Fig7.png", dpi=600)
plt.close(fig)
