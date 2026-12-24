plt.rcParams["font.family"] = "serif"

plt.rcParams["font.serif"] = ["Times New Roman"]

plt.rcParams["mathtext.fontset"] = "custom"

plt.rcParams["mathtext.rm"] = "Times New Roman"

plt.rcParams["mathtext.it"] = "Times New Roman:italic"

plt.rcParams["mathtext.bf"] = "Times New Roman:bold"

plt.rcParams["axes.unicode_minus"] = False

plt.rcParams["axes.linewidth"] = 0.6

RANDOM_STATE = 42

TOP_DEPENDENCE_N = 4

FIG_WIDTH = 7.09

FIG_HEIGHT = 9.84

X_COLS = ["C", "H", "O", "N", "S", "Mois", "Ash", "VM", "FC", "Temp", "ER", "S/B", "Time", "P", "Size"]

TARGETS_TO_PLOT = ["LHV", "H2", "CO", "CO2", "CH4"]

PROXIMATE_FEATURES = ["Mois", "Ash", "VM", "FC"]

ULTIMATE_FEATURES = ["C", "H", "O", "N", "S"]

CONDITION_FEATURES = ["Temp", "ER", "S/B", "Time", "P", "Size"]

GROUP_ORDER = ["Proximate Composition", "Ultimate Composition", "Gasification Conditions"]

GROUP_COLORS = {
    "Proximate Composition": "#00A6B2",
    "Ultimate Composition": "#7FB77E",
    "Gasification Conditions": "#F27C8A",
    "Others": "#B0B0B0",
}

FEATURE_CMAP = LinearSegmentedColormap.from_list(
    "feature_low_high", ["#B7E4A8", "#8BB8A8", "#4F6D9A", "#1F2D66"]
)

POS_COLOR = "#F7C5C5"

NEG_COLOR = "#B8D4E8"

SHADE_ALPHA = 0.50

DEPENDENCE_SCATTER_COLOR = "#6FA8DC"

DEPENDENCE_CURVE_COLOR = "black"

DEPENDENCE_CI_COLOR = "gray"

BAR_YTICK_SIZE = 6.0

BAR_XTICK_SIZE = 6.0

BAR_LABEL_SIZE = 6.0

BAR_VALUE_SIZE = 6.0

BAR_LEGEND_SIZE = 6.0

PIE_TEXT_SIZE = 6.0

SWARM_YTICK_SIZE = 6.0

SWARM_XTICK_SIZE = 6.0

SWARM_LABEL_SIZE = 6.0

COLORBAR_LABEL_SIZE = 6.0

COLORBAR_TICK_SIZE = 6.0

PANEL_LABEL_SIZE = 8.0

DEPENDENCE_LABEL_SIZE = 6.0

DEPENDENCE_TICK_SIZE = 6.0

DEPENDENCE_LEGEND_SIZE = 6.0

DEPENDENCE_LINE_WIDTH = 1.2

DEPENDENCE_SCATTER_SIZE = 8.0


def display_feature_name(feature):
    """返回适合论文图显示的输入变量名称。"""
    name_map = {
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

    return name_map.get(feature, str(feature))


def display_feature_name_with_unit(feature):
    """返回最右侧单特征依赖图使用的变量名称和单位。"""
    feature_unit_map = {
        "Temp": r"Temp ($^\circ$C)",
        "ER": "ER (-)",
        "S/B": "S/B (-)",
        "Time": "Time (min)",
        "P": "P (kPa)",
        "Size": "Size (mm)",
        "Mois": "Mois (wt.%)",
        "Ash": "Ash (wt.%)",
        "VM": "VM (wt.%)",
        "FC": "FC (wt.%)",
        "C": "C (wt.%)",
        "H": "H (wt.%)",
        "O": "O (wt.%)",
        "N": "N (wt.%)",
        "S": "S (wt.%)",
    }
    return feature_unit_map.get(feature, display_feature_name(feature))


def display_target_name(target):
    """返回适合论文图显示的输出变量名称。"""
    target_map = {"LHV": "LHV", "H2": r"H$_2$", "CO": "CO", "CO2": r"CO$_2$", "CH4": r"CH$_4$"}
    return target_map.get(target, str(target))


def get_feature_group(feature):
    """判断特征属于哪一类。"""
    if feature in PROXIMATE_FEATURES:
        return "Proximate Composition"
    if feature in ULTIMATE_FEATURES:
        return "Ultimate Composition"
    if feature in CONDITION_FEATURES:
        return "Gasification Conditions"
    return "Others"


def index_to_panel_letter(index):
    """
    将0、1、2……转换为：
    a、b、c……z、aa、ab……
    """
    index = index + 1
    letters = ""
    while index > 0:
        index, remainder = divmod(index - 1, 26)
        letters = chr(97 + remainder) + letters
    return f"({letters})"


def add_panel_label_outside(fig, axes, label, x_offset=0.007, y_offset=0.003):
    """
    将面板编号标在图框外部左上角。
    参数：
    fig：整张Figure
    axes：单个坐标轴，或者由多个坐标轴组成的列表
    label：面板编号，如(a)
    x_offset：向左移动的距离，使用Figure相对坐标
    y_offset：向上移动的距离，使用Figure相对坐标
    """

    # 单幅图也转换为列表
    if not isinstance(axes, (list, tuple, np.ndarray)):
        axes = [axes]
    # 获取这一幅图或这一组图的整体边界
    positions = [axis.get_position() for axis in axes]

    group_left = min(position.x0 for position in positions)

    group_top = max(position.y1 for position in positions)

    # 使用Figure坐标，标在图框外部左上角
    fig.text(
        group_left - x_offset,
        group_top + y_offset,
        label,
        transform=fig.transFigure,
        ha="left",
        va="bottom",
        fontsize=PANEL_LABEL_SIZE,
        fontweight="bold",
        fontfamily="Times New Roman",
        color="black",
        zorder=100,
        clip_on=False,
    )


def find_zero_crossings(x_grid, fitted_curve):
    """
    找出GAM曲线与SHAP=0水平线的交点。

    这些点代表：
    特征由负向影响转为正向影响，
    或由正向影响转为负向影响的阈值。
    """

    x_grid = np.asarray(x_grid)
    fitted_curve = np.asarray(fitted_curve)

    curve_sign = np.where(fitted_curve >= 0, 1, -1)

    crossing_indices = np.where(np.diff(curve_sign) != 0)[0]

    crossing_records = []

    for crossing_index in crossing_indices:
        x0 = x_grid[crossing_index]
        x1 = x_grid[crossing_index + 1]

        y0 = fitted_curve[crossing_index]
        y1 = fitted_curve[crossing_index + 1]

        if abs(y1 - y0) > 1e-12:
            crossing_x = x0 - y0 * (x1 - x0) / (y1 - y0)
        else:
            crossing_x = x0

        if y0 < 0 and y1 >= 0:
            transition = "Negative to Positive"
            effect_before = "Negative"
            effect_after = "Positive"

        else:
            transition = "Positive to Negative"
            effect_before = "Positive"
            effect_after = "Negative"

        crossing_records.append(
            {
                "Feature_value": crossing_x,
                "Fitted_SHAP": 0.0,
                "Transition": transition,
                "Effect_before": effect_before,
                "Effect_after": effect_after,
            }
        )

    return crossing_records


def find_local_extrema(x_grid, fitted_curve):
    """
    找出GAM曲线的一阶导数变号位置：
    正到负为局部最大值；
    负到正为局部最小值。
    """

    x_grid = np.asarray(x_grid)
    fitted_curve = np.asarray(fitted_curve)

    if len(x_grid) < 5:
        return []

    first_derivative = np.gradient(fitted_curve, x_grid)

    derivative_sign = np.where(first_derivative >= 0, 1, -1)

    candidate_indices = np.where(np.diff(derivative_sign) != 0)[0] + 1

    # 避免非常接近的多个候选点重复输出
    minimum_index_distance = max(3, len(x_grid) // 40)

    selected_indices = []

    for candidate_index in candidate_indices:
        if (
            len(selected_indices) == 0
            or candidate_index - selected_indices[-1] >= minimum_index_distance
        ):
            selected_indices.append(candidate_index)

    extrema_records = []

    for selected_index in selected_indices:
        previous_derivative = first_derivative[max(0, selected_index - 1)]

        next_derivative = first_derivative[min(len(first_derivative) - 1, selected_index + 1)]

        if previous_derivative > 0 and next_derivative < 0:
            point_type = "Local maximum"
            direction = "Increasing to Decreasing"

        elif previous_derivative < 0 and next_derivative > 0:
            point_type = "Local minimum"
            direction = "Decreasing to Increasing"

        else:
            continue

        extrema_records.append(
            {
                "Feature_value": x_grid[selected_index],
                "Fitted_SHAP": fitted_curve[selected_index],
                "Point_type": point_type,
                "Direction": direction,
            }
        )

    return extrema_records


def shade_positive_negative(axis, x_grid, fitted_curve):
    """添加正负区间背景，并在零点阈值处绘制竖虚线。"""

    y_min, y_max = axis.get_ylim()

    positive_mask = fitted_curve >= 0
    negative_mask = fitted_curve < 0

    axis.fill_between(
        x_grid,
        y_min,
        y_max,
        where=positive_mask,
        color=POS_COLOR,
        alpha=SHADE_ALPHA,
        linewidth=0,
        interpolate=True,
        zorder=0,
    )

    axis.fill_between(
        x_grid,
        y_min,
        y_max,
        where=negative_mask,
        color=NEG_COLOR,
        alpha=SHADE_ALPHA,
        linewidth=0,
        interpolate=True,
        zorder=0,
    )

    zero_crossings = find_zero_crossings(x_grid, fitted_curve)

    for crossing in zero_crossings:
        axis.axvline(crossing["Feature_value"], color="gray", linestyle="--", linewidth=0.65, zorder=1)

    axis.set_ylim(y_min, y_max)
