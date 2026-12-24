TOP_K = 5

A4_WIDTH_IN = 210 / 25.4

A4_HEIGHT_IN = 297 / 25.4

FIGURE_WIDTH = A4_WIDTH_IN

FIGURE_HEIGHT = A4_HEIGHT_IN * 5 / 6

LEGEND_Y_POSITION = 0.024

AXIS_LABEL_FONT_SIZE = 8.6

TICK_LABEL_FONT_SIZE = 8.1

PANEL_LETTER_FONT_SIZE = 12.5

POINT_LABEL_FONT_SIZE = 7.7

LEGEND_FONT_SIZE = 7.4

ULTIMATE_VARS = [
    "C",
    "H",
    "O",
    "N",
    "S",
]

PROXIMATE_VARS = [
    "Mois",
    "Ash",
    "VM",
    "FC",
]

CONDITION_VARS = [
    "Temp",
    "ER",
    "S/B",
    "Time",
    "P",
    "Size",
]

INPUT_VARS = ULTIMATE_VARS + PROXIMATE_VARS + CONDITION_VARS

TREATMENTS = [
    "Temp",
    "ER",
    "S/B",
]

OUTCOMES = [
    "LHV",
    "H2",
    "CO",
    "CO2",
    "CH4",
]

TARGET_LABELS = {
    "LHV": "LHV",
    "H2": r"H$_2$",
    "CO": "CO",
    "CO2": r"CO$_2$",
    "CH4": r"CH$_4$",
}

TREATMENT_LABELS = {
    "Temp": "Temp",
    "ER": "ER",
    "S/B": "S/B",
}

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

plt.rcParams["axes.linewidth"] = 0.8

FEATURE_COLORS = {
    "C": "#8DD17E",
    "H": "#E15759",
    "O": "#FF9D9A",
    "N": "#B699D2",
    "S": "#9C755F",
    "Mois": "#4E9BD3",
    "Ash": "#C9CF3A",
    "VM": "#59A14F",
    "FC": "#F28E2B",
    "Temp": "#A0CBE8",
    "ER": "#FFBE7D",
    "S/B": "#D4A6C8",
    "Time": "#F1CE63",
    "P": "#BAB0AC",
    "Size": "#76B7B2",
}

GROUP_MARKERS = {
    "Ultimate composition": "D",
    "Proximate composition": "s",
    "Gasification conditions": "o",
}


def get_group(
    feature: str,
) -> str:
    """
    返回变量所属类别。
    """

    if feature in ULTIMATE_VARS:
        return "Ultimate composition"

    if feature in PROXIMATE_VARS:
        return "Proximate composition"

    return "Gasification conditions"


def ceil_to_step(
    value: float,
    step: float = 5.0,
) -> float:
    """
    将坐标轴上限向上取整到指定步长。
    """

    if not np.isfinite(value) or value <= 0:
        return step

    return max(
        step,
        math.ceil(value / step) * step,
    )


def calculate_axis_limits(
    pair_results: dict,
) -> tuple[
    dict,
    dict,
]:
    """
    同一个Treatment列统一横坐标范围；
    同一个Outcome行统一纵坐标范围。
    """

    x_limits = {}

    for treatment in TREATMENTS:
        maximum_value = max(
            pair_results[
                (
                    treatment,
                    outcome,
                )
            ]["SHAP_Percent_Treatment"].max()
            for outcome in OUTCOMES
        )

        x_limits[treatment] = ceil_to_step(
            value=(maximum_value * 1.12),
            step=5.0,
        )

    y_limits = {}

    for outcome in OUTCOMES:
        maximum_value = max(
            pair_results[
                (
                    treatment,
                    outcome,
                )
            ]["SHAP_Percent_Outcome"].max()
            for treatment in TREATMENTS
        )

        y_limits[outcome] = ceil_to_step(
            value=(maximum_value * 1.12),
            step=5.0,
        )

    return (
        x_limits,
        y_limits,
    )


def adjust_panel_labels(
    axis: plt.Axes,
    text_objects: list,
    point_x: np.ndarray,
    point_y: np.ndarray,
) -> None:
    """
    避免主要候选变量标签与散点或坐标轴边界重叠。
    """

    if len(text_objects) == 0:
        return

    if HAS_ADJUST_TEXT:
        try:
            adjust_text(
                text_objects,
                x=point_x,
                y=point_y,
                ax=axis,
                expand=(
                    1.35,
                    1.50,
                ),
                force_text=(
                    0.75,
                    0.95,
                ),
                force_static=(
                    0.55,
                    0.75,
                ),
                force_pull=(
                    0.01,
                    0.01,
                ),
                max_move=(
                    18,
                    18,
                ),
                ensure_inside_axes=True,
                min_arrow_len=2,
                arrowprops={
                    "arrowstyle": "-",
                    "color": "0.35",
                    "linewidth": 0.45,
                },
            )

        except TypeError:
            adjust_text(
                text_objects,
                x=point_x,
                y=point_y,
                ax=axis,
                expand_text=(
                    1.35,
                    1.50,
                ),
                expand_points=(
                    1.30,
                    1.45,
                ),
                force_text=(
                    0.75,
                    0.95,
                ),
                force_points=(
                    0.55,
                    0.75,
                ),
                arrowprops={
                    "arrowstyle": "-",
                    "color": "0.35",
                    "linewidth": 0.45,
                },
            )


def draw_one_panel(
    axis: plt.Axes,
    panel_data: pd.DataFrame,
    treatment: str,
    outcome: str,
    x_maximum: float,
    y_maximum: float,
) -> dict:
    """
    绘制一个双模型SHAP面板。

    规则：
    1. 所有变量均绘制；
    2. 只有Primary_Selected=True的变量使用红色边框；
    3. 只有Primary_Selected=True的变量显示名称；
    4. 标签根据散点位置自动选择方向；
    5. 标签最后使用adjustText避让。
    """

    x_threshold = float(panel_data["SHAP_Percent_Treatment"].nlargest(TOP_K).min())

    y_threshold = float(panel_data["SHAP_Percent_Outcome"].nlargest(TOP_K).min())

    y_fraction = y_threshold / y_maximum if y_maximum > 0 else 0

    y_fraction = float(
        np.clip(
            y_fraction,
            0,
            1,
        )
    )

    # -------------------------------------------------------------------------
    # 右上区域背景
    # -------------------------------------------------------------------------

    axis.axvspan(
        x_threshold,
        x_maximum,
        ymin=y_fraction,
        ymax=1,
        color="#E15759",
        alpha=0.052,
        zorder=0,
    )

    all_x = panel_data["SHAP_Percent_Treatment"].to_numpy(dtype=float)

    all_y = panel_data["SHAP_Percent_Outcome"].to_numpy(dtype=float)

    selected_texts = []

    # -------------------------------------------------------------------------
    # 绘制全部变量散点
    # -------------------------------------------------------------------------

    for _, row in panel_data.iterrows():
        variable = row["Variable"]

        variable_group = row["Variable_Group"]

        is_primary = bool(row["Primary_Selected"])

        x_value = float(row["SHAP_Percent_Treatment"])

        y_value = float(row["SHAP_Percent_Outcome"])

        axis.scatter(
            x_value,
            y_value,
            # 首要候选变量散点稍大
            s=(64 if is_primary else 36),
            marker=GROUP_MARKERS[variable_group],
            facecolor=FEATURE_COLORS[variable],
            # 只有首要候选变量使用红色边框
            edgecolor=("#C00000" if is_primary else "black"),
            linewidth=(1.70 if is_primary else 0.60),
            alpha=0.97,
            zorder=3,
        )

        # ---------------------------------------------------------------------
        # 只标注首要候选变量
        # ---------------------------------------------------------------------

        if is_primary:
            x_ratio = x_value / x_maximum if x_maximum > 0 else 0

            y_ratio = y_value / y_maximum if y_maximum > 0 else 0

            # 点在右侧时，标签放在左边
            if x_ratio >= 0.70:
                x_offset = -9

                horizontal_alignment = "right"

            else:
                x_offset = 9

                horizontal_alignment = "left"

            # 点在顶部时，标签放在下方
            if y_ratio >= 0.78:
                y_offset = -9

                vertical_alignment = "top"

            else:
                y_offset = 9

                vertical_alignment = "bottom"

            # 点非常靠近左上角时，向右下移动，
            # 避免与面板字母A—O重叠
            if x_ratio <= 0.20 and y_ratio >= 0.72:
                x_offset = 11

                y_offset = -10

                horizontal_alignment = "left"

                vertical_alignment = "top"

            # 点非常靠近右上角时，向左下移动
            if x_ratio >= 0.80 and y_ratio >= 0.72:
                x_offset = -11

                y_offset = -10

                horizontal_alignment = "right"

                vertical_alignment = "top"

            text_object = axis.annotate(
                variable,
                xy=(
                    x_value,
                    y_value,
                ),
                xytext=(
                    x_offset,
                    y_offset,
                ),
                textcoords="offset points",
                fontsize=POINT_LABEL_FONT_SIZE,
                fontweight="bold",
                ha=horizontal_alignment,
                va=vertical_alignment,
                bbox={
                    "facecolor": "white",
                    "edgecolor": "none",
                    "alpha": 0.90,
                    "pad": 0.18,
                },
                arrowprops={
                    "arrowstyle": "-",
                    "color": "0.35",
                    "linewidth": 0.42,
                    "shrinkA": 1,
                    "shrinkB": 3,
                },
                annotation_clip=True,
                zorder=6,
            )

            selected_texts.append(text_object)

    # -------------------------------------------------------------------------
    # Top 5阈值线
    # -------------------------------------------------------------------------

    axis.axvline(
        x=x_threshold,
        color="gray",
        linestyle="--",
        linewidth=0.72,
        alpha=0.88,
        zorder=1,
    )

    axis.axhline(
        y=y_threshold,
        color="gray",
        linestyle="--",
        linewidth=0.72,
        alpha=0.88,
        zorder=1,
    )

    # -------------------------------------------------------------------------
    # 坐标轴范围与样式
    # -------------------------------------------------------------------------

    axis.set_xlim(
        0,
        x_maximum,
    )

    axis.set_ylim(
        0,
        y_maximum,
    )

    axis.grid(
        linestyle="--",
        linewidth=0.36,
        alpha=0.40,
        zorder=0,
    )

    axis.tick_params(
        axis="both",
        labelsize=TICK_LABEL_FONT_SIZE,
        width=0.72,
        length=3.0,
        pad=1.5,
    )

    axis.set_xlabel(
        (f"X–{TREATMENT_LABELS[treatment]} importance (%)"),
        fontsize=AXIS_LABEL_FONT_SIZE,
        labelpad=2.0,
    )

    axis.set_ylabel(
        (f"X–{TARGET_LABELS[outcome]} importance (%)"),
        fontsize=AXIS_LABEL_FONT_SIZE,
        labelpad=2.0,
    )

    return {
        "Axis": axis,
        "Texts": selected_texts,
        "Point_X": all_x,
        "Point_Y": all_y,
    }


def build_feature_legend_handles() -> list:
    """
    构建全部变量图例。
    """

    legend_handles = []

    for variable in INPUT_VARS:
        group_name = get_group(variable)

        legend_handles.append(
            Line2D(
                [0],
                [0],
                marker=GROUP_MARKERS[group_name],
                linestyle="none",
                markerfacecolor=FEATURE_COLORS[variable],
                markeredgecolor="black",
                markeredgewidth=0.60,
                markersize=6.7,
                label=variable,
            )
        )

    return legend_handles


def plot_all_panels(
    pair_results: dict,
    x_limits: dict,
    y_limits: dict,
) -> None:
    """
    面板编号按列优先：

    A-E：Temp
    F-J：ER
    K-O：S/B

    每列由上到下：

    LHV
    H2
    CO
    CO2
    CH4
    """

    figure, axes = plt.subplots(
        nrows=5,
        ncols=3,
        figsize=(
            FIGURE_WIDTH,
            FIGURE_HEIGHT,
        ),
    )

    panel_letters = list("ABCDEFGHIJKLMNO")

    label_adjustment_jobs = []

    panel_information = []

    letter_index = 0

    # -------------------------------------------------------------------------
    # 绘制全部面板
    # -------------------------------------------------------------------------

    for column_index, treatment in enumerate(TREATMENTS):
        for row_index, outcome in enumerate(OUTCOMES):
            axis = axes[
                row_index,
                column_index,
            ]

            adjustment_job = draw_one_panel(
                axis=axis,
                panel_data=pair_results[
                    (
                        treatment,
                        outcome,
                    )
                ],
                treatment=treatment,
                outcome=outcome,
                x_maximum=x_limits[treatment],
                y_maximum=y_limits[outcome],
            )

            label_adjustment_jobs.append(adjustment_job)

            panel_information.append(
                {
                    "Axis": axis,
                    "Letter": panel_letters[letter_index],
                }
            )

            letter_index += 1

    # -------------------------------------------------------------------------
    # 图例
    # -------------------------------------------------------------------------

    feature_handles = build_feature_legend_handles()

    # 红色外框只表示每个面板联合SHAP得分最高的变量
    primary_handle = Line2D(
        [0],
        [0],
        marker="o",
        linestyle="none",
        markerfacecolor="white",
        markeredgecolor="#C00000",
        markeredgewidth=1.70,
        markersize=6.9,
        label="Primary candidate",
    )

    figure.legend(
        handles=(feature_handles + [primary_handle]),
        loc="lower center",
        # 数值越小，图例位置越靠下
        bbox_to_anchor=(
            0.5,
            LEGEND_Y_POSITION,
        ),
        ncol=8,
        frameon=False,
        fontsize=LEGEND_FONT_SIZE,
        handletextpad=0.28,
        columnspacing=0.70,
        labelspacing=0.38,
        borderaxespad=0,
    )

    # -------------------------------------------------------------------------
    # 子图间距
    # -------------------------------------------------------------------------

    figure.subplots_adjust(
        left=0.100,
        right=0.995,
        top=0.992,
        bottom=0.094,
        wspace=0.22,
        hspace=0.30,
    )

    # 先确定最终布局
    figure.canvas.draw()

    # -------------------------------------------------------------------------
    # 调整首要候选变量标签
    # -------------------------------------------------------------------------

    for adjustment_job in label_adjustment_jobs:
        adjust_panel_labels(
            axis=adjustment_job["Axis"],
            text_objects=adjustment_job["Texts"],
            point_x=adjustment_job["Point_X"],
            point_y=adjustment_job["Point_Y"],
        )

    # -------------------------------------------------------------------------
    # 标签调整后添加面板编号
    # -------------------------------------------------------------------------

    for information in panel_information:
        information["Axis"].text(
            0.025,
            0.965,
            information["Letter"],
            transform=information["Axis"].transAxes,
            ha="left",
            va="top",
            fontsize=PANEL_LETTER_FONT_SIZE,
            fontweight="bold",
            zorder=20,
        )

    figure.canvas.draw()

    # -------------------------------------------------------------------------
    # 保存图片
    # -------------------------------------------------------------------------

    return figure
