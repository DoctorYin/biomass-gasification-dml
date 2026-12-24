top4_feature_records = []
raw_dependence_records = []
gam_curve_records = []
zero_crossing_records = []
local_extrema_records = []
key_turning_point_records = []


# =============================================================================
# 27. 创建综合Figure
# =============================================================================
fig = plt.figure(figsize=(FIG_WIDTH, FIG_HEIGHT), facecolor="white", constrained_layout=False)

# 保存需要添加编号的图或图组
panel_label_groups = []

# 左侧区域占2/3，右侧占1/3
outer_grid = fig.add_gridspec(
    nrows=len(TARGETS_TO_PLOT),
    ncols=2,
    width_ratios=[2.0, 1.0],
    hspace=0.15,
    wspace=0.15,
    left=0.055,
    right=0.985,
    bottom=0.045,
    top=0.985,
)


# =============================================================================
# 28. 依赖图图例
# 每幅依赖图都会单独调用
# =============================================================================
dependence_legend_handles = [
    Line2D(
        [0],
        [0],
        color=DEPENDENCE_CURVE_COLOR,
        linewidth=DEPENDENCE_LINE_WIDTH,
        label="GAM Fitting curve",
    ),
    Patch(facecolor=NEG_COLOR, alpha=SHADE_ALPHA, edgecolor="gray", linewidth=0.4, label="Negative"),
    Patch(facecolor=POS_COLOR, alpha=SHADE_ALPHA, edgecolor="gray", linewidth=0.4, label="Positive"),
]


# =============================================================================
# 29. 按目标变量逐行绘图
# =============================================================================
for target_index, target in enumerate(TARGETS_TO_PLOT):
    print(f"正在绘制：{target}")

    target_result = SHAP_RESULTS[target]

    shap_values = target_result["shap_values"]

    X_explain_raw = target_result["X_explain_raw"].copy()

    original_indices = target_result["original_indices"]

    model_name = target_result["model_name"]

    target_display = display_target_name(target)

    # -------------------------------------------------------------------------
    # 当前目标的重要性表
    # -------------------------------------------------------------------------
    target_importance_df = importance_df[importance_df["Target"] == target].copy()

    target_importance_df = target_importance_df.sort_values("Importance_rank").reset_index(drop=True)

    feature_order = target_importance_df["Feature"].tolist()

    top_dependence_features = feature_order[:TOP_DEPENDENCE_N]

    y_positions = np.arange(len(feature_order))

    for feature_rank, feature in enumerate(top_dependence_features, start=1):
        feature_row = target_importance_df[target_importance_df["Feature"] == feature].iloc[0]

        top4_feature_records.append(
            {
                "Target": target,
                "Model": model_name,
                "Rank": feature_rank,
                "Feature": feature,
                "Mean_abs_SHAP": feature_row["Mean_abs_SHAP"],
                "Importance_percent": feature_row["Importance_percent"],
                "Group": feature_row["Group"],
            }
        )

    # =========================================================================
    # 左侧内部设置为3列：
    #
    # 第1列：条形图
    # 第2列：蜂群图
    # 第3列：颜色条
    #
    # 第1、2列宽度严格相同，因此两幅主图绘图区长宽一致。
    # =========================================================================
    # =========================================================================
    # 左侧布局：
    # 条形图—较大空隙—蜂群图—较小空隙—颜色条
    # =========================================================================
    left_grid = outer_grid[target_index, 0].subgridspec(
        nrows=1,
        ncols=5,
        width_ratios=[
            1.0,  # 最左侧条形图
            0.12,  # 条形图与蜂群图之间的距离
            1.0,  # 中间蜂群图
            0.01,  # 蜂群图与颜色条之间的距离
            0.045,  # Feature Value颜色条
        ],
        wspace=0,
    )

    ax_bar = fig.add_subplot(left_grid[0, 0])

    ax_swarm = fig.add_subplot(left_grid[0, 2])

    colorbar_axis = fig.add_subplot(left_grid[0, 4])

    # =========================================================================
    # 右侧区域：
    # 外层第1行放共享图例
    # 外层第2行放2×2依赖图
    # =========================================================================
    right_outer_grid = outer_grid[target_index, 1].subgridspec(
        nrows=2,
        ncols=1,
        height_ratios=[
            0.08,  # 共享图例区域高度
            1.0,  # 4幅依赖图区域
        ],
        hspace=0.02,  # 只控制图例与4幅图之间的距离
    )

    # -------------------------------------------------------------------------
    # 顶部共享图例
    # -------------------------------------------------------------------------
    dependence_legend_axis = fig.add_subplot(right_outer_grid[0, 0])

    dependence_legend_axis.axis("off")

    dependence_legend_axis.legend(
        handles=dependence_legend_handles,
        loc="center",
        bbox_to_anchor=(0.50, 0.30),
        ncol=3,
        frameon=False,
        fontsize=DEPENDENCE_LEGEND_SIZE,
        handlelength=1.5,
        handletextpad=0.35,
        columnspacing=1.20,
        borderaxespad=0,
    )

    # -------------------------------------------------------------------------
    # 下面4幅依赖图使用单独的2×2网格
    # -------------------------------------------------------------------------
    dependence_grid = right_outer_grid[1, 0].subgridspec(
        nrows=2,
        ncols=2,
        wspace=0.30,
        hspace=0.32,  # 单独控制上下两排依赖图的距离
    )

    dependence_axes = []

    for dependence_row in range(2):
        for dependence_column in range(2):
            dependence_axes.append(fig.add_subplot(dependence_grid[dependence_row, dependence_column]))

    # =========================================================================
    # A. Mean |SHAP value|条形图
    # =========================================================================
    bar_colors = [GROUP_COLORS[get_feature_group(feature)] for feature in feature_order]

    ax_bar.barh(
        y_positions,
        target_importance_df["Importance_percent"],
        color=bar_colors,
        edgecolor="white",
        linewidth=0.5,
    )

    ax_bar.set_yticks(y_positions)

    ax_bar.set_yticklabels(
        [display_feature_name(feature) for feature in feature_order], fontsize=BAR_YTICK_SIZE
    )

    ax_bar.invert_yaxis()

    # 按要求删除for LHV等内容
    ax_bar.set_xlabel(
        "Mean |SHAP| contribution (%)", fontsize=BAR_LABEL_SIZE, fontweight="bold", labelpad=3
    )

    maximum_percent = target_importance_df["Importance_percent"].max()

    ax_bar.set_xlim(0, maximum_percent * 2)

    ax_bar.tick_params(axis="x", direction="in", length=2.0, width=0.6, labelsize=BAR_XTICK_SIZE, pad=1)

    ax_bar.tick_params(axis="y", direction="in", length=2.0, width=0.6, labelsize=BAR_YTICK_SIZE, pad=1)

    ax_bar.xaxis.set_major_locator(MaxNLocator(nbins=4))

    for bar_index, percentage_value in enumerate(target_importance_df["Importance_percent"]):
        ax_bar.text(
            percentage_value + maximum_percent * 0.018,
            bar_index,
            f"{percentage_value:.1f}%",
            va="center",
            ha="left",
            fontsize=BAR_VALUE_SIZE,
            fontweight="bold",
        )

    for spine in ax_bar.spines.values():
        spine.set_linewidth(0.6)

    # 面板编号放在左上角
    panel_base_index = target_index * 3

    panel_label_groups.append(([ax_bar], index_to_panel_letter(panel_base_index)))

    # -------------------------------------------------------------------------
    # 条形图分类图例
    # -------------------------------------------------------------------------
    bar_legend_handles = [
        Patch(facecolor=GROUP_COLORS["Proximate Composition"], label="Proximate Composition"),
        Patch(facecolor=GROUP_COLORS["Ultimate Composition"], label="Ultimate Composition"),
        Patch(facecolor=GROUP_COLORS["Gasification Conditions"], label="Gasification Conditions"),
    ]

    ax_bar.legend(
        handles=bar_legend_handles,
        loc="upper right",
        bbox_to_anchor=(0.98, 0.72),
        frameon=False,
        fontsize=BAR_LEGEND_SIZE,
        handlelength=0.9,
        handletextpad=0.30,
        borderpad=0.15,
        labelspacing=0.25,
    )

    # -------------------------------------------------------------------------
    # 内嵌饼图
    # -------------------------------------------------------------------------
    group_sum = (
        target_importance_df.groupby("Group")["Mean_abs_SHAP"].sum().reindex(GROUP_ORDER).fillna(0)
    )

    group_percent = group_sum / group_sum.sum() * 100

    pie_axis = inset_axes(
        ax_bar,
        width="48%",
        height="48%",
        bbox_to_anchor=(0.1, 0.13, 0.85, 0.85),
        bbox_transform=ax_bar.transAxes,
        loc="lower right",
        borderpad=0,
    )

    pie_axis.pie(
        group_percent.values,
        colors=[GROUP_COLORS[group] for group in GROUP_ORDER],
        autopct="%1.1f%%",
        startangle=120,
        explode=[0.05, 0.05, 0.05],
        shadow=True,
        wedgeprops={"linewidth": 0.6, "edgecolor": "white"},
        textprops={"fontsize": PIE_TEXT_SIZE, "fontweight": "bold"},
    )

    pie_axis.set_aspect("equal")

    pie_axis.set_xticks([])
    pie_axis.set_yticks([])

    # =========================================================================
    # B. SHAP蜂群图
    # =========================================================================
    np.random.seed(RANDOM_STATE + target_index)

    scatter_for_colorbar = None

    for swarm_index, feature in enumerate(feature_order):
        feature_index = X_COLS.index(feature)

        feature_shap_values = shap_values[:, feature_index]

        feature_raw_values = X_explain_raw[feature].to_numpy(dtype=float)

        feature_minimum = np.nanmin(feature_raw_values)

        feature_maximum = np.nanmax(feature_raw_values)

        if abs(feature_maximum - feature_minimum) < 1e-12:
            normalized_feature_values = np.zeros_like(feature_raw_values)

        else:
            normalized_feature_values = (feature_raw_values - feature_minimum) / (
                feature_maximum - feature_minimum
            )

        vertical_jitter = np.random.normal(loc=0, scale=0.08, size=len(feature_shap_values))

        scatter_y_positions = (
            np.full_like(feature_shap_values, swarm_index, dtype=float) + vertical_jitter
        )

        scatter_for_colorbar = ax_swarm.scatter(
            feature_shap_values,
            scatter_y_positions,
            c=normalized_feature_values,
            cmap=FEATURE_CMAP,
            s=4.5,
            alpha=0.78,
            edgecolors="none",
            rasterized=True,
        )

    ax_swarm.axvline(0, color="gray", linewidth=0.6, linestyle="-")

    ax_swarm.grid(axis="y", linestyle="-", alpha=0.10)

    ax_swarm.set_yticks(y_positions)

    ax_swarm.set_yticklabels(
        [display_feature_name(feature) for feature in feature_order], fontsize=SWARM_YTICK_SIZE
    )

    ax_swarm.invert_yaxis()

    # 按要求删除for LHV等内容
    ax_swarm.set_xlabel(
        "SHAP value (Impact on model output)", fontsize=SWARM_LABEL_SIZE, fontweight="bold", labelpad=3
    )

    ax_swarm.tick_params(
        axis="x", direction="in", length=2.0, width=0.6, labelsize=SWARM_XTICK_SIZE, pad=1
    )

    ax_swarm.tick_params(
        axis="y", direction="in", length=2.0, width=0.6, labelsize=SWARM_YTICK_SIZE, pad=1
    )

    ax_swarm.xaxis.set_major_locator(MaxNLocator(nbins=4))

    for spine in ax_swarm.spines.values():
        spine.set_linewidth(0.6)

    panel_label_groups.append(([ax_swarm], index_to_panel_letter(panel_base_index + 1)))
    # -------------------------------------------------------------------------
    # 蜂群图颜色条
    # 颜色条单独占一列，不会压缩蜂群图宽度
    # -------------------------------------------------------------------------
    colorbar = fig.colorbar(scatter_for_colorbar, cax=colorbar_axis)

    colorbar.set_label("Feature Value", fontsize=COLORBAR_LABEL_SIZE, fontweight="bold", labelpad=-14)

    colorbar.set_ticks([0, 1])

    colorbar.set_ticklabels(["Low", "High"])

    colorbar.ax.tick_params(labelsize=COLORBAR_TICK_SIZE, length=2.0, width=0.6)

    for spine in colorbar_axis.spines.values():
        spine.set_linewidth(0.6)

    # =========================================================================
    # C. Top 4单特征依赖图
    # =========================================================================
    for dependence_index, feature in enumerate(top_dependence_features):
        dependence_axis = dependence_axes[dependence_index]

        feature_rank = dependence_index + 1

        feature_index = X_COLS.index(feature)

        x_feature_values = X_explain_raw[feature].to_numpy(dtype=float)

        y_feature_shap = shap_values[:, feature_index]

        # ---------------------------------------------------------------------
        # 保存依赖图原始数据
        # ---------------------------------------------------------------------
        for sample_position in range(len(x_feature_values)):
            raw_dependence_records.append(
                {
                    "Target": target,
                    "Model": model_name,
                    "Feature_rank": feature_rank,
                    "Feature": feature,
                    "Sample_position": sample_position + 1,
                    "Original_row_index": original_indices[sample_position],
                    "Feature_value": x_feature_values[sample_position],
                    "SHAP_value": y_feature_shap[sample_position],
                }
            )

        # ---------------------------------------------------------------------
        # 绘制散点
        # ---------------------------------------------------------------------
        dependence_axis.scatter(
            x_feature_values,
            y_feature_shap,
            s=DEPENDENCE_SCATTER_SIZE,
            facecolor=DEPENDENCE_SCATTER_COLOR,
            edgecolor="white",
            linewidth=0.20,
            alpha=0.70,
            zorder=3,
            rasterized=True,
        )

        # ---------------------------------------------------------------------
        # GAM拟合
        # ---------------------------------------------------------------------
        fitted_result = gam_curve(x_feature_values, y_feature_shap, grid_number=200)

        if fitted_result is not None:
            (x_grid, fitted_curve, lower_bound, upper_bound, fitting_method) = fitted_result

            y_all_minimum = np.nanmin([np.nanmin(y_feature_shap), np.nanmin(lower_bound)])

            y_all_maximum = np.nanmax([np.nanmax(y_feature_shap), np.nanmax(upper_bound)])

            # -----------------------------------------------------------------
            # 保存GAM曲线
            # -----------------------------------------------------------------
            for grid_index in range(len(x_grid)):
                current_effect = "Positive" if fitted_curve[grid_index] >= 0 else "Negative"

                gam_curve_records.append(
                    {
                        "Target": target,
                        "Model": model_name,
                        "Feature_rank": feature_rank,
                        "Feature": feature,
                        "Fitting_method": fitting_method,
                        "Grid_index": grid_index + 1,
                        "Feature_value": x_grid[grid_index],
                        "Fitted_SHAP": fitted_curve[grid_index],
                        "CI_lower_95": lower_bound[grid_index],
                        "CI_upper_95": upper_bound[grid_index],
                        "Effect": current_effect,
                    }
                )

            # -----------------------------------------------------------------
            # 零点阈值
            # -----------------------------------------------------------------
            zero_crossings = find_zero_crossings(x_grid, fitted_curve)

            for crossing_order, crossing in enumerate(zero_crossings, start=1):
                zero_record = {
                    "Target": target,
                    "Model": model_name,
                    "Feature_rank": feature_rank,
                    "Feature": feature,
                    "Crossing_order": crossing_order,
                    "Feature_value": crossing["Feature_value"],
                    "Fitted_SHAP": crossing["Fitted_SHAP"],
                    "Transition": crossing["Transition"],
                    "Effect_before": crossing["Effect_before"],
                    "Effect_after": crossing["Effect_after"],
                }

                zero_crossing_records.append(zero_record)

                key_turning_point_records.append(
                    {
                        "Target": target,
                        "Model": model_name,
                        "Feature_rank": feature_rank,
                        "Feature": feature,
                        "Priority": "Primary",
                        "Point_type": "Zero crossing threshold",
                        "Feature_value": crossing["Feature_value"],
                        "Fitted_SHAP": 0.0,
                        "Direction_or_transition": crossing["Transition"],
                        "Interpretation": ("The fitted SHAP effect changes sign at this feature value."),
                    }
                )

            # -----------------------------------------------------------------
            # 局部极值
            # -----------------------------------------------------------------
            local_extrema = find_local_extrema(x_grid, fitted_curve)

            for extrema_order, extrema in enumerate(local_extrema, start=1):
                extrema_record = {
                    "Target": target,
                    "Model": model_name,
                    "Feature_rank": feature_rank,
                    "Feature": feature,
                    "Extrema_order": extrema_order,
                    "Point_type": extrema["Point_type"],
                    "Feature_value": extrema["Feature_value"],
                    "Fitted_SHAP": extrema["Fitted_SHAP"],
                    "Direction": extrema["Direction"],
                }

                local_extrema_records.append(extrema_record)

                key_turning_point_records.append(
                    {
                        "Target": target,
                        "Model": model_name,
                        "Feature_rank": feature_rank,
                        "Feature": feature,
                        "Priority": "Secondary",
                        "Point_type": extrema["Point_type"],
                        "Feature_value": extrema["Feature_value"],
                        "Fitted_SHAP": extrema["Fitted_SHAP"],
                        "Direction_or_transition": extrema["Direction"],
                        "Interpretation": (
                            "The GAM fitted trend changes direction at this feature value."
                        ),
                    }
                )

        else:
            y_all_minimum = np.nanmin(y_feature_shap)

            y_all_maximum = np.nanmax(y_feature_shap)

        # ---------------------------------------------------------------------
        # 设置纵轴范围
        # ---------------------------------------------------------------------
        y_range = y_all_maximum - y_all_minimum

        if not np.isfinite(y_range) or y_range < 1e-12:
            y_range = 1.0

        y_padding = y_range * 0.08

        dependence_axis.set_ylim(y_all_minimum - y_padding, y_all_maximum + y_padding)

        # ---------------------------------------------------------------------
        # 背景、置信区间、拟合曲线
        # ---------------------------------------------------------------------
        if fitted_result is not None:
            shade_positive_negative(dependence_axis, x_grid, fitted_curve)

            dependence_axis.fill_between(
                x_grid,
                lower_bound,
                upper_bound,
                color=DEPENDENCE_CI_COLOR,
                alpha=0.25,
                linewidth=0,
                zorder=4,
            )

            dependence_axis.plot(
                x_grid,
                fitted_curve,
                color=DEPENDENCE_CURVE_COLOR,
                linewidth=DEPENDENCE_LINE_WIDTH,
                zorder=5,
            )

        # SHAP=0水平线
        dependence_axis.axhline(0, color="gray", linestyle="--", linewidth=0.65, zorder=2)

        # ---------------------------------------------------------------------
        # 坐标轴字体与左侧主图统一
        # ---------------------------------------------------------------------
        dependence_axis.set_xlabel(
            display_feature_name_with_unit(feature),
            fontsize=DEPENDENCE_LABEL_SIZE,
            fontweight="bold",
            fontfamily="Times New Roman",
            labelpad=1.2,
        )

        dependence_axis.set_ylabel(
            "SHAP value", fontsize=DEPENDENCE_LABEL_SIZE, fontweight="bold", labelpad=1.2
        )

        dependence_axis.tick_params(
            axis="both", labelsize=DEPENDENCE_TICK_SIZE, direction="out", length=2.0, width=0.6, pad=1
        )

        dependence_axis.xaxis.set_major_locator(MaxNLocator(nbins=3))

        dependence_axis.yaxis.set_major_locator(MaxNLocator(nbins=3))

        for tick_label in dependence_axis.get_xticklabels() + dependence_axis.get_yticklabels():
            tick_label.set_fontfamily("Times New Roman")

        for spine in dependence_axis.spines.values():
            spine.set_linewidth(0.6)

            spine.set_color("black")

    # 右侧4幅依赖图作为一个整体，只使用一个面板编号
    panel_label_groups.append(
        ([dependence_legend_axis] + dependence_axes, index_to_panel_letter(panel_base_index + 2))
    )

# =============================================================================
# 30. 整理Excel数据
# =============================================================================
