# Fig5：读取调用方提供的CATE_df，绘制15组效应及区间。
import string
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ===============================
# 字体
# ===============================
plt.rcParams.update(
    {
        "font.family": "Times New Roman",
        "font.size": 15,
        "axes.labelsize": 15,
        "xtick.labelsize": 13,
        "ytick.labelsize": 13,
    }
)

# ===============================
# 读取数据
# ===============================


# ===============================
# 参数
# ===============================
Treatments = ["Temp", "ER", "S/B"]
Outcomes = ["LHV", "H2", "CO", "CO2", "CH4"]

Model_colors = {"LDML": "#56B4E9", "CFDML": "#F4A6A6", "NPDML": "#76C7C0"}

# ===============================
# Moderator单位
# ===============================
Moderator_units = {
    "Ash": "wt.%",
    "VM": "wt.%",
    "Mois": "wt.%",
    "C": "wt.%",
    "Size": "mm",
    "Time": "min",
    "Temp": "°C",
}


# ===============================
# 正体下标格式
# ===============================
def label_format(x):
    return str(x).replace("H2", "H₂").replace("CO2", "CO₂").replace("CH4", "CH₄")


# ===============================
# 创建画布
# ===============================
fig, axes = plt.subplots(5, 3, figsize=(12, 16))
plt.subplots_adjust(left=0.08, right=0.97, bottom=0.05, top=0.98, wspace=0.32, hspace=0.40)

letters = list(string.ascii_lowercase)
panel = 0

# ===============================
# 绘制15组CATE
# ===============================
for i, outcome in enumerate(Outcomes):
    for j, treatment in enumerate(Treatments):
        ax = axes[i, j]

        temp = CATE_df[(CATE_df["Treatment"] == treatment) & (CATE_df["Outcome"] == outcome)].copy()

        if len(temp) == 0:
            ax.axis("off")
            panel += 1
            continue

        temp = temp.sort_values("Moderator_value")

        model = temp["Model"].iloc[0]
        color = Model_colors.get(model, "#56B4E9")

        x = temp["Moderator_value"].values
        y = temp["CATE"].values
        y_low = temp["CI_low"].values
        y_high = temp["CI_high"].values

        # ===============================
        # CATE曲线
        # ===============================
        ax.plot(x, y, color=color, linewidth=2.2, label=model)

        # ===============================
        # 95%置信区间
        # ===============================
        ax.fill_between(x, y_low, y_high, color=color, alpha=0.25)

        # ===============================
        # 零效应线
        # ===============================
        ax.axhline(0, color="gray", linestyle=":", linewidth=0.8)

        # ===============================
        # 横坐标：Moderator + 单位
        # ===============================
        moderator = temp["Moderator"].iloc[0]
        unit = Moderator_units.get(moderator, "")

        if unit:
            xlabel = f"{moderator} ({unit})"
        else:
            xlabel = moderator

        ax.set_xlabel(xlabel, fontsize=14)

        # ===============================
        # 纵坐标
        # ===============================
        ax.set_ylabel("CATE", fontsize=14)

        # ===============================
        # 模型标签
        # ===============================
        ax.text(
            0.05,
            0.92,
            model,
            transform=ax.transAxes,
            fontsize=11,
            fontweight="bold",
            bbox=dict(facecolor="white", alpha=0.7, edgecolor="none"),
        )

        # ===============================
        # 子图编号
        # ===============================
        ax.text(
            -0.18,
            1.08,
            f"({letters[panel]})",
            transform=ax.transAxes,
            fontsize=16,
            fontweight="bold",
            family="Times New Roman",
        )

        # ===============================
        # 完整边框
        # ===============================
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(1)

        panel += 1

# ===============================
# 保存
# ===============================
