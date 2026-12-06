"""Plotting helpers for EDA. All labels in English."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TARGET = "class"
BAD = 0  # in load_german_credit: 1 = good, 0 = bad

# ordinal features: display in code order, not by frequency
ORDINAL_COLS = ["checking_status", "savings_status", "employment", "credit_history", "job"]

# features with <= 4 distinct values -> bar chart, not histogram
DISCRETE_NUMERIC = ["installment_commitment", "residence_since", "existing_credits", "num_dependents"]

CONTINUOUS_NUMERIC = ["duration", "credit_amount", "age"]

def plot_conditional_good_vs_bad(df, target="class", good=1, bad=0,
                                 ncols=3, min_support=20, figsize=None,
                                 annotate_diff=True):
    """Grouped bars: P(level | good) vs P(level | bad) for categorical features."""
    
    cols = [c for c in df.columns if df[c].dtype == object]
    nrows = int(np.ceil(len(cols) / ncols))
    
    # 1. Динамический figsize: увеличиваем высоту в зависимости от количества строк
    if figsize is None:
        figsize = (14, 5 * nrows) 
        
    # 2. Используем constrained_layout=True вместо tight_layout() в конце.
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, constrained_layout=True)
    axes = np.atleast_1d(axes).ravel()

    good_mask = df[target] == good
    bad_mask = df[target] == bad
    n_good, n_bad = int(good_mask.sum()), int(bad_mask.sum())

    for ax, col in zip(axes, cols):
        counts = df[col].value_counts().sort_index()
        levels = counts.index.tolist()

        p_good = np.array([(df.loc[good_mask, col] == l).sum() / n_good for l in levels])
        p_bad = np.array([(df.loc[bad_mask, col] == l).sum() / n_bad for l in levels])

        x = np.arange(len(levels))
        w = 0.4
        
        ax.bar(x - w/2, p_good, w, color="#1EBC78", alpha=0.85, label=f"Good (n={n_good})")
        ax.bar(x + w/2, p_bad, w, color="#C44E52", alpha=0.85, label=f"Bad (n={n_bad})")

        for i, n in enumerate(counts.values):
            if n < min_support:
                ax.axvspan(i - 0.5, i + 0.5, color="grey", alpha=0.10, zorder=0)

        if annotate_diff:
            for i in range(len(levels)):
                diff = p_bad[i] - p_good[i]
                if abs(diff) >= 0.03:
                    # 3. Добавляем небольшой отступ сверху (умножаем на 1.15), 
                    # чтобы аннотации не прилипали к заголовку графика
                    y = max(p_good[i], p_bad[i]) * 1.15 + 0.01
                    sign = "+" if diff > 0 else ""
                    ax.text(i, y, f"{sign}{diff:.2f}", ha="center", va="bottom",
                            fontsize=15, color="#7B1E1E", fontweight='bold')

        ax.set_xticks(x)
        # 4. Уменьшили fontsize до 10. Размер 15 слишком велик для сетки графиков 
        # и вызывает наезжание подписей одного графика на другой.
        ax.set_xticklabels([str(l) for l in levels], rotation=45, ha="right", fontsize=10)
        
        # 5. Чуть увеличили размер заголовка графика для читаемости (7 было слишком мало)
        ax.set_title(col, fontsize=13, fontweight='bold')
        ax.set_ylabel("P(level | class)", fontsize=11)
        ax.tick_params(labelsize=15)
        
        # 6. Фиксируем верхнюю границу Y, чтобы аннотации всегда помещались
        max_val = max(p_good.max() if len(p_good)>0 else 0, p_bad.max() if len(p_bad)>0 else 0)
        ax.set_ylim(0, max_val * 1.25)

    # Скрываем пустые подграфики
    for ax in axes[len(cols):]:
        ax.axis("off")
        
    # Легенда
    axes[0].legend(fontsize=10, loc="upper center")
    
    # 7. Общий заголовок с небольшим отступом (y=1.02), хотя constrained_layout обычно справляется и без этого
    fig.suptitle(f"P(level | good) vs P(level | bad)  (grey = level with n < {min_support})", 
                 fontsize=14, fontweight='bold', y=1.02)
    
    # Убираем fig.tight_layout(), так как мы используем constrained_layout=True при создании figure
    
    return fig

def plot_correlation(df: pd.DataFrame, cols: list[str], method: str = "spearman"):
    corr = df[cols].corr(method=method)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)), cols, rotation=45, ha="right")
    ax.set_yticks(range(len(cols)), cols)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center",
                    fontsize=7, color="white" if abs(corr.iloc[i, j]) > 0.5 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    ax.set_title(f"Numeric feature correlations ({method})")
    fig.tight_layout()
    return fig

def plot_all_features_by_class(df, target="class", good=1, bad=0,
                               ncols=4, min_support=20, figsize=None):
    """Grid of ALL features split by class.

    - Discrete (<=5 unique values): grouped bars P(level|good) vs P(level|bad).
    - Continuous (>5 unique): overlaid density histograms (good vs bad).
    """
    # 1. ИСПРАВЛЕНИЕ: Убираем возможные дубликаты имен столбцов в DataFrame 
    # (это самая частая причина "двойной" отрисовки одних и тех же графиков)
    feat_cols = list(dict.fromkeys([c for c in df.columns if c != target]))
    
    # Определяем типы данных (учитываем и category, и object)
    cat_cols = [c for c in feat_cols if pd.api.types.is_object_dtype(df[c]) or str(df[c].dtype) == 'category']
    num_cols = [c for c in feat_cols if pd.api.types.is_numeric_dtype(df[c])]
    
    disc_num = [c for c in num_cols if df[c].nunique() <= 5]
    cont_num = [c for c in num_cols if c not in disc_num]

    # 2. ИСПРАВЛЕНИЕ: Добавляем cat_cols в список (в оригинале они терялись)
    ordered = disc_num + cont_num

    nrows = int(np.ceil(len(ordered) / ncols))
    
    # 3. Динамический figsize: высота автоматически подстраивается под количество рядов
    if figsize is None:
        figsize = (18, 5 * nrows) 

    # 4. Используем constrained_layout=True вместо fig.tight_layout() в конце.
    # Это современный и надежный способ, который корректно учитывает suptitle и подписи.
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, constrained_layout=True)
    axes = np.atleast_1d(axes).ravel()

    good_mask = df[target] == good
    bad_mask = df[target] == bad
    n_good, n_bad = int(good_mask.sum()), int(bad_mask.sum())

    for ax, col in zip(axes, ordered):
        if col in cat_cols or col in disc_num:
            counts = df[col].value_counts()
            levels = sorted(counts.index, key=str)
            p_good = np.array([(df.loc[good_mask, col] == l).sum() / n_good for l in levels])
            p_bad = np.array([(df.loc[bad_mask, col] == l).sum() / n_bad for l in levels])

            x = np.arange(len(levels))
            w = 0.4
            ax.bar(x - w/2, p_good, w, color="#1EBC78", alpha=0.85, label="good")
            ax.bar(x + w/2, p_bad, w, color="#C44E52", alpha=0.85, label="bad")

            for i, lvl in enumerate(levels):
                if counts.get(lvl, 0) < min_support:
                    ax.axvspan(i - 0.5, i + 0.5, color="grey", alpha=0.10, zorder=0)

            ax.set_xticks(x)
            # Оптимальный размер шрифта для подписей, чтобы они не наезжали друг на друга
            ax.set_xticklabels([str(l) for l in levels], rotation=45, ha="right", fontsize=8)
            
            kind = "cat" if col in cat_cols else "discrete"
            ax.set_title(f"{col} ({kind})", fontsize=15, fontweight='bold')
            ax.set_ylabel("P(level | class)", fontsize=14)
            
            # 5. Добавляем запас сверху (20%), чтобы аннотации или столбцы не прилипали к заголовку
            max_val = max(p_good.max() if len(p_good)>0 else 0, p_bad.max() if len(p_bad)>0 else 0)
            ax.set_ylim(0, max_val * 1.2)

        else:
            # Непрерывные признаки
            valid_data = df[col].dropna()
            if len(valid_data) > 0:
                bins = np.histogram_bin_edges(valid_data, bins=30)
                ax.hist(df.loc[good_mask, col].dropna(), bins=bins, density=True,
                        color="#1EBC78", alpha=0.6, label="good", edgecolor='black', linewidth=0.5)
                ax.hist(df.loc[bad_mask, col].dropna(), bins=bins, density=True,
                        color="#C44E52", alpha=0.6, label="bad", edgecolor='black', linewidth=0.5)
            
            ax.set_title(f"{col} (continuous)", fontsize=15, fontweight='bold')
            ax.set_ylabel("Density", fontsize=9)

        ax.tick_params(labelsize=15)

    # Скрываем пустые подграфики, если их больше, чем признаков
    for ax in axes[len(ordered):]:
        ax.axis("off")
        
    # Легенда
    if len(ordered) > 0:
        axes[0].legend(fontsize=9, loc="upper right")
        
    # 6. Общий заголовок с явным отступом сверху (y=1.02)
    fig.suptitle(f"All features, split by class  (good n={n_good}, bad n={n_bad}; grey = n < {min_support})",
                 fontsize=14, fontweight='bold', y=1.02)
    
    return fig

def plot_categorical_grid(df, cols, ncols=3, figsize=(12, 10)):
    """Grid of bar charts: value counts for each categorical feature.

    Bars are sorted by level code (A11 < A12 < ...), not by frequency —
    this makes ordinal trends visible on the x-axis.
    """
    import numpy as np
    import matplotlib.pyplot as plt

    nrows = int(np.ceil(len(cols) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
    axes = np.atleast_1d(axes).ravel()

    for ax, col in zip(axes, cols):
        vc = df[col].value_counts().sort_index()
        ax.bar(vc.index.astype(str), vc.values, color="#4C72B0")
        ax.set_title(col, fontsize=9)
        ax.set_ylabel("Count", fontsize=8)
        ax.tick_params(axis="x", rotation=45, labelsize=7)
        ax.tick_params(axis="y", labelsize=7)
        for lbl in ax.get_xticklabels():
            lbl.set_ha("right")

    for ax in axes[len(cols):]:
        ax.axis("off")

    fig.tight_layout()
    return fig

def plot_all_categorical(df: pd.DataFrame, ncols: int = 4, figsize=(16, 12)):
    """Distribution of ALL categorical features (13 in German Credit)."""
    cols = [c for c in df.columns if df[c].dtype == object]
    return plot_categorical_grid(df, cols, ncols=ncols, figsize=figsize)

def plot_all_numeric(df: pd.DataFrame, ncols: int = 4, figsize=(16, 8)):
    """Distribution of ALL numeric features (7 in German Credit).

    Features with <=5 distinct values are plotted as bar charts (they are
    effectively categorical), the rest as histograms.
    """
    numeric = [c for c in df.columns
               if c != "class" and pd.api.types.is_numeric_dtype(df[c])]
    discrete = [c for c in numeric if df[c].nunique() <= 5]
    continuous = [c for c in numeric if c not in discrete]

    fig, axes = plt.subplots(
        int(np.ceil(len(numeric) / ncols)), ncols, figsize=figsize
    )
    axes = np.atleast_1d(axes).ravel()

    for ax, col in zip(axes, numeric):
        if col in discrete:
            vc = df[col].value_counts().sort_index()
            ax.bar(vc.index.astype(str), vc.values, color="#4C72B0")
            ax.set_title(f"{col} (discrete)")
        else:
            ax.hist(df[col], bins=30, color="#4C72B0", edgecolor="white")
            ax.set_title(f"{col} (continuous)")
        ax.set_ylabel("Count")

    for ax in axes[len(numeric):]:
        ax.axis("off")
    fig.tight_layout()
    return fig

def plot_numeric_by_class(df, cols=None, target="class", good=1, bad=0,
                          ncols=3, figsize=(12, 4), log_features=None,
                          show_means=True):
    """Boxplots of numeric features, split by class (good vs bad).

    Each panel: two boxes side by side — good (blue) and bad (red).
    Medians annotated below each box; n per class shown in the x-labels.

    Parameters
    ----------
    cols : list[str] | None
        Features to plot. If None, all numeric features except target are used.
    log_features : list[str] | None
        Features to plot on a log y-axis (useful for right-skewed, e.g.
        credit_amount).
    show_means : bool
        If True, mark class means with a small triangle (useful for skewed
        distributions, where mean differs from median).
    """
    import numpy as np
    import matplotlib.pyplot as plt

    if cols is None:
        cols = [c for c in df.columns
                if c != target and pd.api.types.is_numeric_dtype(df[c])]
    log_features = set(log_features or [])

    nrows = int(np.ceil(len(cols) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)
    axes = axes.ravel()

    good_mask = df[target] == good
    bad_mask = df[target] == bad
    n_good, n_bad = int(good_mask.sum()), int(bad_mask.sum())

    for ax, col in zip(axes, cols):
        data_good = df.loc[good_mask, col].dropna().values
        data_bad = df.loc[bad_mask, col].dropna().values

        bp = ax.boxplot(
            [data_good, data_bad],
            labels=[f"good (n={n_good})", f"bad (n={n_bad})"],
            patch_artist=True,
            widths=0.55,
            showfliers=True,
            flierprops=dict(marker=".", markersize=3, alpha=0.4,
                            markerfacecolor="grey", markeredgecolor="grey"),
            medianprops=dict(color="black", linewidth=1.4),
            whiskerprops=dict(linewidth=1.0),
            capprops=dict(linewidth=1.0),
        )
        bp["boxes"][0].set_facecolor("#1B9423"); bp["boxes"][0].set_alpha(0.7)
        bp["boxes"][1].set_facecolor("#C44E52"); bp["boxes"][1].set_alpha(0.7)

        if show_means:
            means = [data_good.mean(), data_bad.mean()]
            ax.scatter([1, 2], means, marker="^", s=45, color="black",
                       zorder=3, label="mean")

        med_good, med_bad = np.median(data_good), np.median(data_bad)
        ax.text(1, med_good, f"  {med_good:.0f}", va="center", fontsize=15,
                color="#3D811F", fontweight="bold")
        ax.text(2, med_bad, f"  {med_bad:.0f}", va="center", fontsize=15,
                color="#7B1E1E", fontweight="bold")

        if col in log_features:
            ax.set_yscale("log")

        ax.set_title(col, fontsize=13)
        ax.set_ylabel(col, fontsize=8)
        ax.tick_params(labelsize=10)
        ax.grid(axis="y", alpha=0.25)

    for ax in axes[len(cols):]:
        ax.axis("off")

    axes[0].legend(fontsize=7, loc="upper right")
    fig.suptitle(f"Distribution of numeric features by class "
                 f"(good n={n_good}, bad n={n_bad})", fontsize=11)
    fig.tight_layout()
    return fig

def plot_ttt_cells_by_class(df, target="class", ncols=3, figsize=(12, 10)):
    """Grid: P(value | positive) vs P(value | negative) for each cell.

    Use this to see which cells discriminate winning vs non-winning positions.
    """
    import numpy as np
    import matplotlib.pyplot as plt

    cells = [c for c in df.columns if c != target]
    nrows = int(np.ceil(len(cells) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
    axes = np.atleast_1d(axes).ravel()

    pos_mask = df[target] == 1
    neg_mask = df[target] == 0
    n_pos, n_neg = int(pos_mask.sum()), int(neg_mask.sum())

    values = ["x", "o", "b"]
    x_pos = np.arange(len(values))
    w = 0.4

    for ax, col in zip(axes, cells):
        p_pos = np.array([(df.loc[pos_mask, col] == v).mean() for v in values])
        p_neg = np.array([(df.loc[neg_mask, col] == v).mean() for v in values])

        ax.bar(x_pos - w/2, p_pos, w, color="#2EC542", alpha=0.85,
               label=f"P(val | positive), n={n_pos}")
        ax.bar(x_pos + w/2, p_neg, w, color="#C44E52", alpha=0.85,
               label=f"P(val | negative), n={n_neg}")

        for i in range(len(values)):
            diff = p_pos[i] - p_neg[i]
            if abs(diff) >= 0.05:
                y = max(p_pos[i], p_neg[i]) + 0.01
                ax.text(i, y, f"{diff:+.2f}", ha="center", va="bottom",
                        fontsize=15, color="#7B1E1E")

        ax.set_xticks(x_pos)
        ax.set_xticklabels(values, fontsize=15)
        ax.set_title(col, fontsize=15)
        ax.set_ylabel("P(value | class)", fontsize=15)
        ax.tick_params(labelsize=15)

    for ax in axes[len(cells):]:
        ax.axis("off")
    axes[0].legend(fontsize=12, loc="lower center")
    fig.suptitle(f"P(value | positive) vs P(value | negative)  "
                 f"(positive n={n_pos}, negative n={n_neg})", fontsize=15)
    fig.tight_layout()
    return fig
