POS_COLOR = "#F7C5C5"

NEG_COLOR = "#B8D4E8"

SHADE_ALPHA = 0.55

plt.rcParams["font.family"] = "serif"

plt.rcParams["font.serif"] = ["Times New Roman"]

plt.rcParams["font.weight"] = "bold"

plt.rcParams["axes.labelweight"] = "bold"

plt.rcParams["axes.titleweight"] = "bold"

plt.rcParams["mathtext.fontset"] = "custom"

plt.rcParams["mathtext.rm"] = "Times New Roman"

plt.rcParams["mathtext.it"] = "Times New Roman:italic"

plt.rcParams["mathtext.bf"] = "Times New Roman:bold"

plt.rcParams["axes.unicode_minus"] = False

SORT_BY_IMPORTANCE = True

input_cols = [
    "C",
    "H",
    "O",
    "N",
    "S",
    "Mois",
    "Ash",
    "VM",
    "FC",
    "Temp",
    "ER",
    "S/B",
    "Time",
    "P",
    "Size",
]

feature_label_map = {
    "C": "C",
    "H": "H",
    "O": "O",
    "N": "N",
    "S": "S",
    "Mois": "Mois",
    "Ash": "Ash",
    "VM": "VM",
    "FC": "FC",
    "Temp": "Temp",
    "ER": "ER",
    "S/B": "S/B",
    "Time": "Time",
    "P": "P",
    "Size": "Size",
}

target_label_map = {"LHV": "LHV", "H2": r"H$_2$", "CO": "CO", "CO2": r"CO$_2$", "CH4": r"CH$_4$"}

FONT_LABEL = 22

FONT_TICK = 22

FONT_PANEL = 22

FONT_TITLE = 22

FONT_SUPTITLE = 22


def shade_pos_neg(ax, xg, yg):
    ymin, ymax = ax.get_ylim()  # 先读取当前纵轴范围，染满整个高度
    # where=条件：只在满足条件的横轴区段铺色
    ax.fill_between(
        xg, ymin, ymax, where=(yg >= 0), color=POS_COLOR, alpha=SHADE_ALPHA, zorder=0, linewidth=0
    )
    ax.fill_between(
        xg, ymin, ymax, where=(yg < 0), color=NEG_COLOR, alpha=SHADE_ALPHA, zorder=0, linewidth=0
    )
    # 找曲线符号变化(正负翻转)的位置，即过零点，画竖虚线
    sign = np.sign(yg)
    cross = np.where(np.diff(sign) != 0)[0]
    for c in cross:
        x0, x1 = xg[c], xg[c + 1]
        y0, y1 = yg[c], yg[c + 1]
        # 线性插值求更精确的过零横坐标
        xc = x0 - y0 * (x1 - x0) / (y1 - y0) if y1 != y0 else x0
        ax.axvline(xc, color="gray", linestyle="--", linewidth=1.0, zorder=1)
    ax.set_ylim(ymin, ymax)


def apply_axis_style(ax):
    ax.tick_params(axis="both", labelsize=FONT_TICK, direction="out", length=3.2, width=1.0, pad=2)

    for tick in ax.get_xticklabels() + ax.get_yticklabels():
        tick.set_fontfamily("Times New Roman")
        tick.set_fontweight("bold")
        tick.set_fontsize(FONT_TICK)

    ax.xaxis.label.set_fontfamily("Times New Roman")
    ax.xaxis.label.set_fontweight("bold")
    ax.xaxis.label.set_fontsize(FONT_LABEL)
    ax.yaxis.label.set_fontfamily("Times New Roman")
    ax.yaxis.label.set_fontweight("bold")
    ax.yaxis.label.set_fontsize(FONT_LABEL)
    for spine in ax.spines.values():
        spine.set_linewidth(1.0)
        spine.set_color("black")


def plot_single_dependence_figure(X_raw, shap_values, outcome_name, save_name):
    """
    Plot all 15 single-feature SHAP dependence plots
    for one prediction target.
    """
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    if SORT_BY_IMPORTANCE:
        feature_idx_order = np.argsort(mean_abs_shap)[::-1]
    else:
        feature_idx_order = np.arange(len(input_cols))
    ordered_features = [input_cols[i] for i in feature_idx_order]

    n_features = len(ordered_features)
    ncols = 3
    nrows = int(np.ceil(n_features / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(17.5, 22.5))

    fig.patch.set_facecolor("white")
    axes = np.array(axes).reshape(-1)
    panel_labels = [f"({chr(97 + i)})" for i in range(n_features)]
    for i, feat in enumerate(ordered_features):
        ax = axes[i]
        feat_idx = input_cols.index(feat)
        x = X_raw[feat].values
        y = shap_values[:, feat_idx]

        # ---- (1) 先画散点 ----
        ax.scatter(
            x,
            y,
            s=24,
            facecolor="#6FA8DC",
            edgecolor="white",
            linewidth=0.35,
            alpha=0.72,
            zorder=3,  # 散点在底色之上
            rasterized=True,
        )

        # ---- (2) 计算 GAM 拟合曲线 + 置信带 ----
        gam_result = saved_gam(outcome_name, "SI", feat)

        # ---- (3) 设定纵轴范围(必须在染色之前定好，否则底色高度不对) ----
        if gam_result is not None:
            xg, yg, lo, hi = gam_result
            y_all_low = np.nanmin([np.nanmin(y), np.nanmin(lo)])
            y_all_high = np.nanmax([np.nanmax(y), np.nanmax(hi)])
        else:
            y_all_low, y_all_high = np.nanmin(y), np.nanmax(y)
        pad = (y_all_high - y_all_low) * 0.08 + 1e-9  # 上下留 8% 空白
        ax.set_ylim(y_all_low - pad, y_all_high + pad)

        # ---- (4) 红蓝底色染色(在散点和曲线下方) ----
        if gam_result is not None:
            shade_pos_neg(ax, xg, yg)

            # ---- (5) 置信带(灰色半透明) ----
            ax.fill_between(xg, lo, hi, color="gray", alpha=0.25, zorder=4, linewidth=0)

            # ---- (6) GAM 拟合曲线(黑色，和参考图一致) ----
            ax.plot(xg, yg, color="black", linewidth=2.2, zorder=5)

        # ---- (7) y=0 水平参考线 ----
        ax.axhline(0, color="gray", linestyle="--", linewidth=1.0, zorder=2)

        ax.text(
            -0.12,
            1.04,
            panel_labels[i],
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=FONT_PANEL,
            fontweight="bold",
            fontfamily="Times New Roman",
            color="black",
        )

        ax.set_title(
            feature_label_map[feat],
            fontsize=FONT_TITLE,
            fontweight="bold",
            pad=8,
            fontfamily="Times New Roman",
        )

        ax.set_xlabel(
            f"Feature value ({UNITS[feat]})",
            fontsize=FONT_LABEL,
            fontweight="bold",
            fontfamily="Times New Roman",
        )

        ax.set_ylabel("SHAP value", fontsize=FONT_LABEL, fontweight="bold", fontfamily="Times New Roman")

        apply_axis_style(ax)

    for j in range(n_features, len(axes)):
        fig.delaxes(axes[j])

    fig.suptitle(
        f"SHAP single-feature dependence plots for {target_label_map[outcome_name]}",
        fontsize=FONT_SUPTITLE,
        fontweight="bold",
        y=0.998,
        fontfamily="Times New Roman",
    )

    # 【新增】图顶部图例：黑线=GAM拟合曲线，蓝块=Negative，红块=Positive
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    legend_handles = [
        Line2D([0], [0], color="black", linewidth=2.2, label="GAM Fitting curve"),
        Patch(facecolor=NEG_COLOR, alpha=SHADE_ALPHA, label="Negative"),
        Patch(facecolor=POS_COLOR, alpha=SHADE_ALPHA, label="Positive"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=3,
        bbox_to_anchor=(0.5, 0.015),
        frameon=False,
        prop={"family": "Times New Roman", "weight": "bold", "size": FONT_TICK + 1},
    )

    plt.subplots_adjust(left=0.070, right=0.985, bottom=0.085, top=0.965, wspace=0.30, hspace=0.42)

    return fig
