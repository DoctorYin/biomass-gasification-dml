# =============================================================================
# 第 1.3 节：箱线图 + 小提琴图 + 直方图（分布可视化）
# 1. 15 个输入变量 X：左侧画箱线图
# 2. 5 个输出变量 Y：左侧画小提琴图
# 3. 所有 20 个变量：右侧统一画直方图
# 4. 最终组成 5 × 4 大图
# =============================================================================
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.gridspec as gridspec

# =============================================================================
# 0. 全局科研绘图风格设置
# =============================================================================
sns.set_theme(style="ticks", font_scale=1.1)
plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman"]
plt.rcParams["mathtext.fontset"] = "custom"
plt.rcParams["mathtext.rm"] = "Times New Roman"
plt.rcParams["mathtext.bf"] = "Times New Roman:bold"
plt.rcParams["axes.unicode_minus"] = False

# =============================================================================
# 1. 读取数据
# =============================================================================
plt.rcParams["font.weight"] = "bold"
plt.rcParams["axes.labelweight"] = "bold"
df = DATA.copy()

# 输入变量 X
X_cols = ["C", "H", "O", "N", "S", "Mois", "Ash", "VM", "FC", "Temp", "ER", "S/B", "Time", "P", "Size"]

# 输出变量 Y
Y_cols = ["LHV", "H2", "CO", "CO2", "CH4"]

# 所有变量
all_cols = X_cols + Y_cols


# =============================================================================
# 2. 单位设置
# =============================================================================
def get_unit(col):
    if col == "Temp":
        return "°C"
    elif col in ["ER", "S/B"]:
        return "-"
    elif col == "Time":
        return "min"
    elif col == "P":
        return "kPa"
    elif col == "Size":
        return "mm"
    elif col == "LHV":
        return "MJ/kg"
    elif col in ["H2", "CO", "CO2", "CH4"]:
        return "vol.%"
    else:
        return "wt.%"


# =============================================================================
# 3. 显示名称设置
# =============================================================================
def get_display_name(col):
    chem_format = {
        "H2": r"H$_{\mathbf{2}}$",
        "CO": "CO",
        "CO2": r"CO$_{\mathbf{2}}$",
        "CH4": r"CH$_{\mathbf{4}}$",
        "LHV": "LHV",
        "Temp": "Temp",
        "Mois": "Mois",
        "VM": "VM",
        "FC": "FC",
    }

    return chem_format.get(col, col)


# =============================================================================
# 4. 数据检查
# =============================================================================
# 检查 Excel 中是否缺少变量
missing_cols = [col for col in all_cols if col not in df.columns]
if missing_cols:
    raise ValueError(f"Excel 文件中缺少以下变量：{missing_cols}")

# 将所有变量强制转换成数值
# 非数值内容自动变成 NaN
for col in all_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# =============================================================================
# 5. 创建画布
# =============================================================================
# 20 个变量 → 5 行 × 4 列
fig = plt.figure(figsize=(22, 15))

outer_gs = gridspec.GridSpec(5, 4, figure=fig, wspace=0.16, hspace=0.20)

# =============================================================================
# 6. 设置颜色
# =============================================================================
# X：箱线图颜色
box_colors = sns.color_palette("tab20", n_colors=len(X_cols))

# Y：小提琴图颜色
violin_colors = sns.color_palette("Pastel1", n_colors=len(Y_cols))

# =============================================================================
# 7. 循环绘制 20 个变量
# =============================================================================
for i, col in enumerate(all_cols):
    # -------------------------------------------------------------------------
    # 7.1 当前变量在 5×4 大图中的位置
    # -------------------------------------------------------------------------
    row = i // 4
    col_idx = i % 4

    # -------------------------------------------------------------------------
    # 7.2 每个变量内部再分成左右两个子图
    # 左：箱线图 / 小提琴图
    # 右：直方图
    # -------------------------------------------------------------------------
    inner_gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer_gs[row, col_idx], wspace=0.03)

    ax = fig.add_subplot(inner_gs[0])

    ax_hist = fig.add_subplot(inner_gs[1], sharey=ax)

    # -------------------------------------------------------------------------
    # 7.3 子图编号
    # -------------------------------------------------------------------------
    letter = chr(97 + i)

    # -------------------------------------------------------------------------
    # 7.4 显示名称与单位
    # -------------------------------------------------------------------------
    display_name = get_display_name(col)

    unit = get_unit(col)

    y_label = f"{display_name} ({unit})"

    # -------------------------------------------------------------------------
    # 7.5 删除当前变量中的缺失值
    # -------------------------------------------------------------------------
    current_data = df[col].dropna()

    # -------------------------------------------------------------------------
    # 7.6 输入变量 X：箱线图
    # -------------------------------------------------------------------------
    if col in X_cols:
        idx = X_cols.index(col)

        plot_color = box_colors[idx]

        sns.boxplot(y=current_data, ax=ax, color=plot_color, width=0.4, fliersize=3, linewidth=1.2)

    # -------------------------------------------------------------------------
    # 7.7 输出变量 Y：小提琴图
    # -------------------------------------------------------------------------
    else:
        idx = Y_cols.index(col)
        plot_color = violin_colors[idx]
        sns.violinplot(y=current_data, ax=ax, color=plot_color, inner="quartile", linewidth=1.2, cut=0)

    # -------------------------------------------------------------------------
    # 7.8 所有变量右侧统一绘制直方图
    # 注意：这里必须放在 if / else 后面
    # 因为此时 plot_color 才已经被定义
    # -------------------------------------------------------------------------
    sns.histplot(
        y=current_data,
        ax=ax_hist,
        color=plot_color,
        bins=15,
        edgecolor="black",
        linewidth=0.5,
        alpha=0.9,
    )

    # =========================================================================
    # 8. 左侧主图美化
    # =========================================================================
    ax.set_xlabel("")
    ax.set_ylabel(y_label, fontsize=16)

    # 箱线图 / 小提琴图不显示横坐标刻度
    ax.set_xticks([])
    ax.tick_params(axis="y", direction="in", length=5, width=1.0, labelsize=14)

    ax.tick_params(axis="x", direction="in", length=4)

    # 子图编号和变量名
    ax.text(
        1.02,
        -0.10,
        f"({letter}) {display_name}",
        transform=ax.transAxes,
        fontsize=16,
        fontweight="bold",
        ha="center",
        va="top",
    )

    # =========================================================================
    # 9. 右侧直方图美化
    # =========================================================================
    # 因为与左侧共享 y 轴，因此不重复显示 y 轴数字
    plt.setp(ax_hist.get_yticklabels(), visible=False)

    ax_hist.set_ylabel("")
    ax_hist.set_xlabel("")
    ax_hist.tick_params(axis="y", length=0)

    ax_hist.tick_params(axis="x", direction="in", length=4, width=1.0, labelsize=14)

    # =========================================================================
    # 10. 边框美化
    # =========================================================================
    for spine in ax.spines.values():
        spine.set_linewidth(1.0)

    for spine in ax_hist.spines.values():
        spine.set_linewidth(1.0)

# =============================================================================
# 11. 调整整张图布局
# =============================================================================
plt.subplots_adjust(top=0.96, bottom=0.06, left=0.06, right=0.98)

# =============================================================================
# 12. 导出高分辨率图片
# =============================================================================
