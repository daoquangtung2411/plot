"""Plot construction functions. Each returns a matplotlib Figure.

All functions share the signature (df, **options) -> plt.Figure so the
Streamlit app can dispatch on plot type generically. Validation errors are
raised as PlotError with a message safe to show directly to the user.
"""

from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D
from scipy import stats

from style import finalize_axes


class PlotError(ValueError):
    pass


def _require(cond: bool, message: str) -> None:
    if not cond:
        raise PlotError(message)


def _new_fig(figsize):
    fig, ax = plt.subplots(figsize=figsize)
    return fig, ax


def scatter(df, x, y, hue=None, size=None, style=None, marker="o", marker_map=None,
            marker_size=None, show_outline=True, outline_color="#FFFFFF", outline_width=0.3,
            palette=None, figsize=(4, 3.2), add_regression=False, point_alpha=0.85,
            title="", xlabel="", ylabel=""):
    _require(x and y, "Choose both an X and a Y column.")
    fig, ax = _new_fig(figsize)
    scatter_kwargs = dict(
        data=df, x=x, y=y, hue=hue, size=size, palette=palette,
        alpha=point_alpha, ax=ax,
        edgecolor=outline_color if show_outline else "none",
        linewidth=outline_width if show_outline else 0,
    )
    if marker_size is not None and size is None:
        scatter_kwargs["s"] = marker_size
    if style:
        scatter_kwargs["style"] = style
        if marker_map:
            scatter_kwargs["markers"] = marker_map
    else:
        scatter_kwargs["marker"] = marker
    sns.scatterplot(**scatter_kwargs)
    if add_regression:
        sns.regplot(
            data=df, x=x, y=y, scatter=False, ax=ax,
            color="black", line_kws={"linewidth": 1.0, "linestyle": "--"},
        )
    ax.set_xlabel(xlabel or x)
    ax.set_ylabel(ylabel or y)
    if title:
        ax.set_title(title)
    finalize_axes(ax)
    fig.tight_layout()
    return fig


def line(df, x, y, hue=None, palette=None, figsize=(4, 3.2), show_markers=True,
         marker="o", marker_map=None, ci=None, title="", xlabel="", ylabel=""):
    _require(x and y, "Choose both an X and a Y column.")
    fig, ax = _new_fig(figsize)
    line_kwargs = dict(data=df, x=x, y=y, hue=hue, palette=palette, ax=ax, errorbar=ci)
    if show_markers:
        if hue and marker_map:
            line_kwargs["style"] = hue
            line_kwargs["markers"] = marker_map
            line_kwargs["dashes"] = False
        else:
            line_kwargs["marker"] = marker
    sns.lineplot(**line_kwargs)
    ax.set_xlabel(xlabel or x)
    ax.set_ylabel(ylabel or y)
    if title:
        ax.set_title(title)
    finalize_axes(ax)
    fig.tight_layout()
    return fig


def _container_hue_labels(ax):
    """Map each ax.containers entry to its real hue-level label.

    container.get_label() returns a placeholder like "_container0" in
    current seaborn — the actual level names only live in the legend's
    handle/label pairs, which share the same order as ax.containers.
    """
    _, labels = ax.get_legend_handles_labels()
    if labels and len(labels) == len(ax.containers):
        return labels
    return [c.get_label() for c in ax.containers]


def bar(df, x, y, hue=None, palette=None, figsize=(4, 3.2), estimator="mean",
        error_bars="sd", bar_label_mode="none", label_decimals=2,
        xtick_rotation=0, y_min=None, y_max=None, title="", xlabel="", ylabel=""):
    _require(x and y, "Choose both an X (category) and a Y (numeric) column.")
    if bar_label_mode == "category":
        _require(hue is not None, "Category-on-bar labels need a Hue column to be set.")
    if y_min is not None and y_max is not None:
        _require(y_min < y_max, "Y min must be less than Y max.")
    fig, ax = _new_fig(figsize)
    errorbar = None if error_bars == "none" else error_bars
    sns.barplot(
        data=df, x=x, y=y, hue=hue, palette=palette, ax=ax,
        estimator=estimator, errorbar=errorbar, capsize=0.12,
        err_kws={"linewidth": 0.8}, edgecolor="black", linewidth=0.6,
    )

    if bar_label_mode == "value":
        for container in ax.containers:
            ax.bar_label(container, fmt=f"%.{label_decimals}f", padding=3)
        ax.margins(y=0.12)
    elif bar_label_mode == "mean_std":
        dispersion = "se" if error_bars == "se" else "sd"
        x_order = [t.get_text() for t in ax.get_xticklabels()]

        def _mean_disp(s):
            m = s.mean()
            d = s.std(ddof=1) if len(s) > 1 else 0.0
            if dispersion == "se" and len(s) > 1:
                d = d / np.sqrt(len(s))
            return m, d

        def _annotate(x_center, m, d):
            y_top = m + d if error_bars != "none" else m
            ax.text(
                x_center, y_top, f"{m:.{label_decimals}f} ± {d:.{label_decimals}f}",
                ha="center", va="bottom",
            )

        if hue:
            # Normal grouped-bar layout: one container per hue level, patches in x order.
            stats = {(str(xv), str(hv)): _mean_disp(sub) for (xv, hv), sub in df.groupby([x, hue])[y]}
            for container, level in zip(ax.containers, _container_hue_labels(ax)):
                for i, patch in enumerate(container.patches):
                    if i >= len(x_order):
                        continue
                    key = (x_order[i], str(level))
                    if key in stats:
                        _annotate(patch.get_x() + patch.get_width() / 2, *stats[key])
        else:
            # Without hue, seaborn may split bars into one single-patch container per
            # category (when a palette is set) instead of one container holding all of
            # them — match by actual x-position rather than trusting container layout.
            stats = {str(xv): _mean_disp(sub) for xv, sub in df.groupby(x)[y]}
            for patch in (p for c in ax.containers for p in c.patches):
                x_center = patch.get_x() + patch.get_width() / 2
                idx = round(x_center)
                if 0 <= idx < len(x_order) and x_order[idx] in stats:
                    _annotate(x_center, *stats[x_order[idx]])
        ax.margins(y=0.2)
    elif bar_label_mode == "category":
        for container, label in zip(ax.containers, _container_hue_labels(ax)):
            ax.bar_label(container, labels=[label] * len(container), rotation=90, padding=3)
        legend = ax.get_legend()
        if legend is not None:
            legend.remove()
        ax.margins(y=0.25)

    if xtick_rotation:
        ha = "right" if 0 < xtick_rotation < 90 else "center"
        for label in ax.get_xticklabels():
            label.set_rotation(xtick_rotation)
            label.set_ha(ha)

    if y_min is not None or y_max is not None:
        ax.set_ylim(bottom=y_min, top=y_max)

    ax.set_xlabel(xlabel or x)
    ax.set_ylabel(ylabel or y)
    if title:
        ax.set_title(title)
    finalize_axes(ax)
    fig.tight_layout()
    return fig


def box(df, x, y, hue=None, palette=None, figsize=(4, 3.2), show_points=True,
        title="", xlabel="", ylabel=""):
    _require(x and y, "Choose both an X (category) and a Y (numeric) column.")
    fig, ax = _new_fig(figsize)
    sns.boxplot(
        data=df, x=x, y=y, hue=hue, palette=palette, ax=ax,
        fliersize=0 if show_points else 2.5, linewidth=0.8, width=0.6,
    )
    if show_points:
        sns.stripplot(
            data=df, x=x, y=y, hue=hue, ax=ax, dodge=bool(hue),
            size=2.5, color="black", alpha=0.5, legend=False,
        )
    ax.set_xlabel(xlabel or x)
    ax.set_ylabel(ylabel or y)
    if title:
        ax.set_title(title)
    finalize_axes(ax)
    fig.tight_layout()
    return fig


def violin(df, x, y, hue=None, palette=None, figsize=(4, 3.2), inner="box",
           title="", xlabel="", ylabel=""):
    _require(x and y, "Choose both an X (category) and a Y (numeric) column.")
    fig, ax = _new_fig(figsize)
    sns.violinplot(
        data=df, x=x, y=y, hue=hue, palette=palette, ax=ax,
        inner=inner, linewidth=0.8, cut=0,
    )
    ax.set_xlabel(xlabel or x)
    ax.set_ylabel(ylabel or y)
    if title:
        ax.set_title(title)
    finalize_axes(ax)
    fig.tight_layout()
    return fig


def histogram(df, x, hue=None, palette=None, figsize=(4, 3.2), bins=30,
              kde=True, stat="count", title="", xlabel="", ylabel=""):
    _require(x, "Choose a column to plot the distribution of.")
    fig, ax = _new_fig(figsize)
    sns.histplot(
        data=df, x=x, hue=hue, palette=palette, ax=ax, bins=bins,
        kde=kde, stat=stat, edgecolor="white", linewidth=0.3, alpha=0.85,
    )
    ax.set_xlabel(xlabel or x)
    ax.set_ylabel(ylabel or stat.capitalize())
    if title:
        ax.set_title(title)
    finalize_axes(ax)
    fig.tight_layout()
    return fig


def kde(df, x, y=None, hue=None, palette=None, figsize=(4, 3.2), fill=True,
        title="", xlabel="", ylabel=""):
    _require(x, "Choose at least an X column.")
    fig, ax = _new_fig(figsize)
    if y:
        sns.kdeplot(data=df, x=x, y=y, hue=hue, palette=palette, ax=ax, fill=fill, thresh=0.05)
    else:
        sns.kdeplot(data=df, x=x, hue=hue, palette=palette, ax=ax, fill=fill, linewidth=1.0)
    ax.set_xlabel(xlabel or x)
    ax.set_ylabel(ylabel or (y or "Density"))
    if title:
        ax.set_title(title)
    finalize_axes(ax)
    fig.tight_layout()
    return fig


def heatmap(df, columns=None, figsize=(4.5, 4), cmap="rocket", annotate=True,
            value_decimals=2, method="pearson", title="", xlabel="", ylabel=""):
    cols = columns or df.select_dtypes(include=np.number).columns.tolist()
    _require(len(cols) >= 2, "Select at least two numeric columns for a correlation heatmap.")
    corr = df[cols].corr(method=method)
    fig, ax = _new_fig(figsize)
    sns.heatmap(
        corr, ax=ax, cmap=cmap, annot=annotate, fmt=f".{value_decimals}f",
        annot_kws={"size": 6}, linewidths=0.4, linecolor="white",
        cbar_kws={"shrink": 0.8, "label": f"{method.capitalize()} r"},
        square=True, vmin=-1, vmax=1,
    )
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")
    if title:
        ax.set_title(title)
    fig.tight_layout()
    return fig


def _dedupe_labels(labels):
    counts = {}
    out = []
    for v in labels:
        counts[v] = counts.get(v, 0) + 1
        out.append(v if counts[v] == 1 else f"{v} (#{counts[v]})")
    return out


def settings_heatmap(df, metric_columns, label_columns=None, normalize="minmax",
                      invert_columns=None, annotate=True, value_fmt=".3f", cmap="rocket",
                      figsize=(5, 4), title="", xlabel="", ylabel=""):
    _require(metric_columns and len(metric_columns) >= 1, "Select at least one metric column.")
    invert_columns = set(invert_columns or [])

    if label_columns:
        labels = df[label_columns].astype(str).agg(" | ".join, axis=1).tolist()
    else:
        labels = df.index.astype(str).tolist()
    labels = _dedupe_labels(labels)

    raw = df[metric_columns].astype(float)
    raw.index = labels

    if normalize == "none":
        color_matrix = raw.copy()
        cbar_label = "Value"
    elif normalize == "minmax":
        span = raw.max() - raw.min()
        color_matrix = (raw - raw.min()) / span.replace(0, 1)
        cbar_label = "Min-max scaled (per column)"
    elif normalize == "zscore":
        std = raw.std().replace(0, 1)
        color_matrix = (raw - raw.mean()) / std
        cbar_label = "Z-score (per column)"
    else:
        raise PlotError(f"Unknown normalization: {normalize}")

    for col in invert_columns:
        if col in color_matrix.columns:
            color_matrix[col] = -color_matrix[col] if normalize == "zscore" else (1 - color_matrix[col])

    fig, ax = _new_fig(figsize)
    annot_data = raw.map(lambda v: format(v, value_fmt)) if annotate else False
    sns.heatmap(
        color_matrix, ax=ax, cmap=cmap, annot=annot_data, fmt="",
        annot_kws={"size": 7}, linewidths=0.5, linecolor="white",
        cbar_kws={"shrink": 0.8, "label": cbar_label},
    )
    for label in ax.get_xticklabels():
        label.set_rotation(30)
        label.set_ha("right")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel or ("Setting" if label_columns else ""))
    if title:
        ax.set_title(title)
    fig.tight_layout()
    return fig


def pivot_heatmap(df, x, y, value, annotate=True, value_decimals=3, cmap="rocket",
                   highlight_best=True, figsize=(4.5, 4), title="", xlabel="", ylabel=""):
    _require(x and y and value, "Choose X, Y, and a Value column.")
    pivot = df.pivot_table(index=y, columns=x, values=value, aggfunc="mean")
    fig, ax = _new_fig(figsize)
    sns.heatmap(
        pivot, ax=ax, cmap=cmap, annot=annotate, fmt=f".{value_decimals}f",
        annot_kws={"size": 7}, linewidths=0.5, linecolor="white",
        cbar_kws={"shrink": 0.8, "label": value},
    )
    if highlight_best and not np.all(np.isnan(pivot.values)):
        r, c = np.unravel_index(np.nanargmax(pivot.values), pivot.values.shape)
        ax.add_patch(plt.Rectangle((c, r), 1, 1, fill=False, edgecolor="black", linewidth=2))
    for label in ax.get_xticklabels():
        label.set_rotation(30)
        label.set_ha("right")
    ax.set_xlabel(xlabel or x)
    ax.set_ylabel(ylabel or y)
    if title:
        ax.set_title(title)
    fig.tight_layout()
    return fig


def _holm_correct(pvals):
    """Holm-Bonferroni step-down correction for a 1D array of p-values."""
    pvals = np.asarray(pvals, dtype=float)
    m = len(pvals)
    order = np.argsort(pvals)
    adjusted = np.empty(m)
    running_max = 0.0
    for rank, idx in enumerate(order):
        running_max = max(running_max, (m - rank) * pvals[idx])
        adjusted[idx] = min(running_max, 1.0)
    return adjusted


def model_significance(df, group, value, pair_id=None, nonparametric=False, correction="holm",
                        alpha=0.05, annotate=True, value_decimals=3, cmap="rocket",
                        figsize=(4.5, 4), title="", xlabel="", ylabel=""):
    """Pairwise statistical comparison between groups (e.g. models) on one metric.

    If `pair_id` is given, each pair of groups is compared on matching pair_id
    rows (e.g. same dataset/fold) with a paired test (paired t / Wilcoxon).
    Otherwise an independent-samples test is used (Welch's t / Mann-Whitney U).
    """
    _require(group and value, "Choose a Model/Group column and a Value column.")
    groups = sorted(df[group].dropna().unique().tolist(), key=str)
    _require(len(groups) >= 2, "Need at least two models/groups to compare.")

    pairs = list(combinations(groups, 2))
    raw_p = []
    for g1, g2 in pairs:
        s1 = df.loc[df[group] == g1]
        s2 = df.loc[df[group] == g2]
        if pair_id:
            merged = s1.set_index(pair_id)[value].rename("a").to_frame().join(
                s2.set_index(pair_id)[value].rename("b"), how="inner"
            )
            _require(len(merged) >= 2, f"Not enough matching '{pair_id}' rows for {g1} vs {g2}.")
            a, b = merged["a"].to_numpy(), merged["b"].to_numpy()
            _, p = stats.wilcoxon(a, b) if nonparametric else stats.ttest_rel(a, b)
        else:
            a, b = s1[value].to_numpy(), s2[value].to_numpy()
            _require(len(a) >= 2 and len(b) >= 2, f"Not enough observations for {g1} vs {g2}.")
            _, p = stats.mannwhitneyu(a, b) if nonparametric else stats.ttest_ind(a, b, equal_var=False)
        raw_p.append(p)

    raw_p = np.array(raw_p)
    if correction == "bonferroni":
        adj_p = np.clip(raw_p * len(raw_p), 0, 1)
    elif correction == "holm":
        adj_p = _holm_correct(raw_p)
    else:
        adj_p = raw_p

    n = len(groups)
    pmat = pd.DataFrame(np.nan, index=groups, columns=groups)
    for (g1, g2), p in zip(pairs, adj_p):
        pmat.loc[g1, g2] = p
        pmat.loc[g2, g1] = p

    def _stars(p):
        if pd.isna(p):
            return ""
        if p < 0.001:
            return "***"
        if p < 0.01:
            return "**"
        if p < alpha:
            return "*"
        return "ns"

    fig, ax = _new_fig(figsize)
    annot = pmat.map(lambda p: "" if pd.isna(p) else f"{p:.{value_decimals}f}\n{_stars(p)}") if annotate else False
    cbar_label = "p-value" + (f" ({correction})" if correction != "none" else "")
    sns.heatmap(
        pmat, ax=ax, mask=np.eye(n, dtype=bool), cmap=cmap, annot=annot, fmt="",
        annot_kws={"size": 6.5}, linewidths=0.5, linecolor="white",
        vmin=0, vmax=1, cbar_kws={"shrink": 0.8, "label": cbar_label},
    )
    for label in ax.get_xticklabels():
        label.set_rotation(30)
        label.set_ha("right")
    ax.set_xlabel(xlabel or group)
    ax.set_ylabel(ylabel or group)
    if title:
        ax.set_title(title)
    fig.tight_layout()
    return fig


def critical_difference_diagram(df, group, value, pair_id, higher_is_better=True,
                                 alpha=0.05, figsize=(6, 3.5), title="", xlabel="", ylabel=""):
    """Classic Demsar-style CD diagram: average ranks of models across paired items
    (e.g. datasets), with a Friedman test and Nemenyi-corrected critical difference
    grouping models that are NOT significantly different (thick bars).
    """
    _require(
        group and value and pair_id,
        "Choose a Model/Group column, a Value column, and a pairing ID column "
        "(e.g. Dataset) — a CD diagram needs every model scored on the same items.",
    )
    wide = df.pivot_table(index=pair_id, columns=group, values=value, aggfunc="mean").dropna(axis=0, how="any")
    k = wide.shape[1]
    n = wide.shape[0]
    _require(k >= 3, "Need at least three models/groups to draw a critical difference diagram.")
    _require(n >= 2, f"Need at least two '{pair_id}' items with complete scores for every model.")

    ranks = wide.rank(axis=1, ascending=not higher_is_better)
    avg_ranks = ranks.mean(axis=0).sort_values()
    names = avg_ranks.index.astype(str).tolist()
    rank_vals = avg_ranks.to_numpy()

    stat, p_friedman = stats.friedmanchisquare(*[wide[c].to_numpy() for c in wide.columns])
    q_alpha = stats.studentized_range.ppf(1 - alpha, k, np.inf) / np.sqrt(2)
    cd = q_alpha * np.sqrt(k * (k + 1) / (6.0 * n))

    # Maximal cliques: runs of adjacent (rank-sorted) models within CD of each other.
    cliques = []
    i = 0
    while i < k:
        j = i
        while j + 1 < k and rank_vals[j + 1] - rank_vals[i] <= cd:
            j += 1
        if j > i:
            cliques.append((i, j))
        i += 1
    cliques = [c for c in cliques if not any(c != c2 and c2[0] <= c[0] and c[1] <= c2[1] for c2 in cliques)]

    # Classic layout: rank axis near the top; models split into a left column
    # (better half) and a right column (worse half), each its own vertical
    # stack of labels, so crowded/near-identical ranks never collide — only
    # the leader line's bend point depends on the exact rank value.
    lo, hi = 1, k
    half = (k + 1) // 2
    left_idx, right_idx = list(range(half)), list(range(half, k))

    y_cd = 0.55
    y_axis = 0.0
    y_ticknum = -0.16
    clique_top, clique_step = -0.36, -0.17
    n_clique_rows = max(len(cliques), 1)
    clique_bottom = clique_top + clique_step * (n_clique_rows - 1)
    label_top = clique_bottom - 0.4
    label_step = -0.44
    n_label_rows = max(len(left_idx), len(right_idx), 1)
    label_bottom = label_top + label_step * (n_label_rows - 1)

    y_top_lim = y_cd + 0.3
    y_bottom_lim = label_bottom - 0.3

    max_name_len = max((len(nm) for nm in names), default=8)
    gap_in = 0.15
    text_w_in = 0.072 * max_name_len + 0.1
    core_w_in = max(figsize[0] - 2.4, 0.8 * (k - 1) + 1.2)
    rank_to_in = core_w_in / (hi - lo)
    gap_rank = gap_in / rank_to_in
    text_rank = text_w_in / rank_to_in

    fig_w_in = (core_w_in + 2 * (gap_in + text_w_in)) / 0.96 + 0.1
    fig_h_in = (y_top_lim - y_bottom_lim) * 1.15
    fig, ax = _new_fig((fig_w_in, max(figsize[1], fig_h_in)))
    ax.set_position((0.01, 0.06, 0.98, 0.80))

    left_margin_x = lo - gap_rank
    right_margin_x = hi + gap_rank
    ax.set_xlim(left_margin_x - text_rank, right_margin_x + text_rank)
    ax.set_ylim(y_bottom_lim, y_top_lim)

    ax.plot([lo, hi], [y_axis, y_axis], color="black", linewidth=1.1)
    for r in range(lo, hi + 1):
        ax.plot([r, r], [y_axis - 0.06, y_axis + 0.06], color="black", linewidth=1.0)
        ax.text(r, y_ticknum, str(r), ha="center", va="top", fontsize=7)

    def _leader(name, r, row, side):
        row_y = label_top + row * label_step
        margin_x = left_margin_x if side == "left" else right_margin_x
        ax.plot([r, r], [y_axis, row_y], color="#999999", linewidth=0.7)
        ax.plot([r, margin_x], [row_y, row_y], color="#999999", linewidth=0.7)
        ax.text(
            margin_x, row_y, name, fontsize=7.5, va="center",
            ha="right" if side == "left" else "left",
        )

    for row, idx in enumerate(left_idx):
        _leader(names[idx], rank_vals[idx], row, "left")
    for row, idx in enumerate(right_idx):
        _leader(names[idx], rank_vals[idx], row, "right")

    y_c = clique_top
    for (i0, j0) in cliques:
        ax.plot([rank_vals[i0], rank_vals[j0]], [y_c, y_c], color="black", linewidth=3.5, solid_capstyle="butt")
        y_c += clique_step

    ax.plot([lo, lo + cd], [y_cd, y_cd], color="black", linewidth=1.5)
    ax.plot([lo, lo], [y_cd - 0.05, y_cd + 0.05], color="black", linewidth=1.5)
    ax.plot([lo + cd, lo + cd], [y_cd - 0.05, y_cd + 0.05], color="black", linewidth=1.5)
    ax.text(lo + cd / 2, y_cd + 0.08, f"CD = {cd:.3f}", ha="center", va="bottom", fontsize=7.5)

    ax.axis("off")
    ttl = title or "Critical Difference Diagram"
    subtitle = f"Friedman χ²={stat:.2f}, p={p_friedman:.4g}  (n={n} items, k={k} models, α={alpha})"
    ax.set_title(f"{ttl}\n{subtitle}", fontsize=8.5)
    return fig


def _declutter(values, min_gap):
    """Nudge a sorted array of label y-positions so consecutive ones are at
    least min_gap apart, without changing their relative order."""
    order = np.argsort(values)
    adjusted = values[order].astype(float).copy()
    for i in range(1, len(adjusted)):
        if adjusted[i] - adjusted[i - 1] < min_gap:
            adjusted[i] = adjusted[i - 1] + min_gap
    out = np.empty_like(adjusted)
    out[order] = adjusted
    return out


def slopegraph(df, category, value_start, value_end, start_label=None, end_label=None,
               decimals=1, palette=None, figsize=(4.2, 5), title="", xlabel="", ylabel=""):
    """Tufte-style slopegraph: two parallel value axes connected by a line per
    category. Reads as trajectories/crossings rather than bars — good for
    paired metrics that aren't a true before/after (e.g. two independent
    '% match to original' scores), where a dumbbell would look like a bar chart.
    """
    _require(
        category and value_start and value_end,
        "Choose a category column and two numeric columns to compare.",
    )
    _require(value_start != value_end, "Choose two different columns to compare.")
    start_label = start_label or value_start
    end_label = end_label or value_end

    d = df[[category, value_start, value_end]].dropna().copy()
    _require(len(d) >= 1, "No complete rows to plot.")
    cats = d[category].astype(str).tolist()
    starts = d[value_start].to_numpy(dtype=float)
    ends = d[value_end].to_numpy(dtype=float)

    colors = palette or ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000", "#F0E442"]

    fig, ax = _new_fig(figsize)
    y_span = max(starts.max(), ends.max()) - min(starts.min(), ends.min())
    min_gap = max(y_span * 0.045, 1e-9)
    left_label_y = _declutter(starts, min_gap)
    right_label_y = _declutter(ends, min_gap)

    for i, (cat, s, e) in enumerate(zip(cats, starts, ends)):
        color = colors[i % len(colors)]
        ax.plot([0, 1], [s, e], color=color, linewidth=1.8, marker="o", markersize=5, zorder=2)
        ax.plot([-0.08, 0], [left_label_y[i], s], color=color, linewidth=0.6, zorder=1)
        ax.plot([1, 1.08], [e, right_label_y[i]], color=color, linewidth=0.6, zorder=1)
        ax.text(-0.1, left_label_y[i], f"{cat}  {s:.{decimals}f}", ha="right", va="center", fontsize=7.5, color=color)
        ax.text(1.1, right_label_y[i], f"{e:.{decimals}f}  {cat}", ha="left", va="center", fontsize=7.5, color=color)

    ax.set_xlim(-1.0, 2.0)
    pad = y_span * 0.08 if y_span > 0 else 1.0
    ax.set_ylim(min(starts.min(), ends.min()) - pad, max(starts.max(), ends.max()) + pad)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([start_label, end_label], fontsize=9)
    ax.tick_params(axis="x", length=0)
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.axvline(0, color="#cccccc", linewidth=0.8, zorder=0)
    ax.axvline(1, color="#cccccc", linewidth=0.8, zorder=0)

    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    fig.tight_layout()
    return fig


def dumbbell(df, category, value_start, value_end, start_label=None, end_label=None,
             sort_by="gap", palette=None, figsize=(5, 3.5), point_size=70,
             annotate_gap=True, gap_decimals=1, title="", xlabel="", ylabel=""):
    """Two paired metrics per category, connected by a line — highlights where
    they diverge (e.g. good on one metric but bad on the other)."""
    _require(
        category and value_start and value_end,
        "Choose a category column and two numeric columns to compare.",
    )
    _require(value_start != value_end, "Choose two different columns to compare.")
    start_label = start_label or value_start
    end_label = end_label or value_end

    d = df[[category, value_start, value_end]].dropna().copy()
    _require(len(d) >= 1, "No complete rows to plot.")
    d["_gap"] = d[value_end] - d[value_start]
    if sort_by == "gap":
        d = d.sort_values("_gap")
    elif sort_by == "start":
        d = d.sort_values(value_start)
    elif sort_by == "end":
        d = d.sort_values(value_end)

    cats = d[category].astype(str).tolist()
    y = np.arange(len(cats))
    colors = palette if palette and len(palette) >= 2 else ["#0072B2", "#D55E00"]
    c_start, c_end = colors[0], colors[1]

    fig, ax = _new_fig(figsize)
    for yi, (_, row) in zip(y, d.iterrows()):
        ax.plot([row[value_start], row[value_end]], [yi, yi], color="#999999", linewidth=1.3, zorder=1)
    ax.scatter(d[value_start], y, s=point_size, color=c_start, edgecolor="white",
               linewidth=0.6, zorder=2, label=start_label)
    ax.scatter(d[value_end], y, s=point_size, color=c_end, edgecolor="white",
               linewidth=0.6, zorder=2, label=end_label)

    if annotate_gap:
        for yi, (_, row) in zip(y, d.iterrows()):
            mid = (row[value_start] + row[value_end]) / 2
            sign = "+" if row["_gap"] >= 0 else "−"
            ax.annotate(
                f"{sign}{abs(row['_gap']):.{gap_decimals}f}",
                xy=(mid, yi), xytext=(0, 7), textcoords="offset points",
                ha="center", fontsize=6.5, color="#555555",
            )

    ax.set_yticks(y)
    ax.set_yticklabels(cats)
    ax.margins(y=0.15)
    ax.set_xlabel(xlabel or "Value")
    ax.set_ylabel(ylabel or category)
    ax.legend(frameon=False)
    if title:
        ax.set_title(title)
    finalize_axes(ax)
    fig.tight_layout()
    return fig


def dumbbell_grouped(df, category, value_start, value_end, group, start_label=None, end_label=None,
                      sort_by="gap", palette=None, figsize=(5.2, 3.5), point_size=70,
                      annotate_gap=True, gap_decimals=1, title="", xlabel="", ylabel=""):
    """Dumbbell plot where the connecting line/dots are colored by a group
    column (e.g. method) instead of by start/end — lets you see which rows
    share a treatment across different categories (hollow dot = start value,
    filled dot = end value; color = group)."""
    _require(
        category and value_start and value_end and group,
        "Choose a category column, two numeric columns to compare, and a group column.",
    )
    _require(value_start != value_end, "Choose two different columns to compare.")
    start_label = start_label or value_start
    end_label = end_label or value_end

    d = df[[category, value_start, value_end, group]].dropna().copy()
    _require(len(d) >= 1, "No complete rows to plot.")
    d[group] = d[group].astype(str)
    d["_gap"] = d[value_end] - d[value_start]
    if sort_by == "gap":
        d = d.sort_values("_gap")
    elif sort_by == "start":
        d = d.sort_values(value_start)
    elif sort_by == "end":
        d = d.sort_values(value_end)

    cats = d[category].astype(str).tolist()
    y = np.arange(len(cats))
    groups = sorted(d[group].unique())
    colors = palette or ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000", "#F0E442"]
    group_color = {g: colors[i % len(colors)] for i, g in enumerate(groups)}

    fig, ax = _new_fig(figsize)
    for yi, (_, row) in zip(y, d.iterrows()):
        c = group_color[row[group]]
        ax.plot([row[value_start], row[value_end]], [yi, yi], color=c, linewidth=1.5, zorder=1)
        ax.scatter(row[value_start], yi, s=point_size, facecolor="white", edgecolor=c,
                   linewidth=1.4, zorder=2)
        ax.scatter(row[value_end], yi, s=point_size, facecolor=c, edgecolor=c,
                   linewidth=1.4, zorder=2)

    if annotate_gap:
        for yi, (_, row) in zip(y, d.iterrows()):
            mid = (row[value_start] + row[value_end]) / 2
            sign = "+" if row["_gap"] >= 0 else "−"
            ax.annotate(
                f"{sign}{abs(row['_gap']):.{gap_decimals}f}",
                xy=(mid, yi), xytext=(0, 7), textcoords="offset points",
                ha="center", fontsize=6.5, color="#555555",
            )

    ax.set_yticks(y)
    ax.set_yticklabels(cats)
    ax.margins(y=0.15)
    ax.set_xlabel(xlabel or "Value")
    ax.set_ylabel(ylabel or category)

    group_handles = [Line2D([0], [0], color=group_color[g], linewidth=2, label=g) for g in groups]
    marker_handles = [
        Line2D([0], [0], marker="o", linestyle="", markerfacecolor="white",
               markeredgecolor="#555555", markersize=6, label=start_label),
        Line2D([0], [0], marker="o", linestyle="", markerfacecolor="#555555",
               markeredgecolor="#555555", markersize=6, label=end_label),
    ]
    ax.legend(handles=group_handles + marker_handles, frameon=False,
              bbox_to_anchor=(1.02, 1), loc="upper left")
    if title:
        ax.set_title(title)
    finalize_axes(ax, legend_outside=False)
    fig.tight_layout()
    return fig


def doppelganger_threshold_strip(df, target, method, value, threshold=0.35, jitter=0.14,
                                  point_size=16, palette=None, figsize=(6.5, 5.5),
                                  title="", xlabel="", ylabel=""):
    """Faceted strip plot (one row per method): per-molecule scores jittered
    by target, with a threshold line splitting pass/fail and each target's
    mean + pass rate annotated. Keeps targets separate so decoy-quality
    signal isn't swamped by target-to-target chemistry differences, which is
    what collapsing everything into one embedding (e.g. UMAP) would do."""
    _require(target and method and value, "Choose a Target, Method, and Value column.")
    d = df[[target, method, value]].dropna().copy()
    d[target] = d[target].astype(str)
    d[method] = d[method].astype(str)
    _require(len(d) >= 1, "No complete rows to plot.")

    targets = sorted(d[target].unique())
    methods = sorted(d[method].unique())
    pass_color, fail_color = (palette[0], palette[1]) if palette and len(palette) >= 2 else ("#009E73", "#D55E00")

    y_min, y_max = float(d[value].min()), float(d[value].max())
    span = (y_max - y_min) or 1.0
    pad = span * 0.15
    y_bottom = max(0.0, y_min - pad)
    y_top = y_max + pad

    fig, axes = plt.subplots(len(methods), 1, figsize=figsize, sharex=True, sharey=True)
    axes = np.atleast_1d(axes)
    rng = np.random.default_rng(0)

    for ax, m in zip(axes, methods):
        sub = d[d[method] == m]
        ax.axhspan(y_bottom, threshold, color=pass_color, alpha=0.07, zorder=0)
        ax.axhspan(threshold, y_top, color=fail_color, alpha=0.06, zorder=0)
        ax.axhline(threshold, color="#444444", linewidth=0.8, linestyle="--", zorder=1)
        for ti, t in enumerate(targets):
            vals = sub.loc[sub[target] == t, value].to_numpy(dtype=float)
            if len(vals) == 0:
                continue
            xs = ti + rng.uniform(-jitter, jitter, size=len(vals))
            colors = np.where(vals < threshold, pass_color, fail_color)
            ax.scatter(xs, vals, s=point_size, c=colors, alpha=0.55, linewidth=0, zorder=2)
            ax.scatter(ti, vals.mean(), marker="D", s=34, facecolor="white",
                       edgecolor="#333333", linewidth=0.9, zorder=3)
            pass_rate = (vals < threshold).mean() * 100
            ax.text(ti, y_bottom + span * 0.04, f"{pass_rate:.0f}%", ha="center", va="bottom",
                    fontsize=6.5, color="#333333")
        ax.annotate(m, xy=(0.99, 0.93), xycoords="axes fraction", fontsize=8,
                    fontweight="bold", va="top", ha="right")
        finalize_axes(ax, legend_outside=False)

    axes[0].set_xlim(-0.5, len(targets) - 0.5)
    axes[0].set_ylim(y_bottom, y_top)
    axes[-1].set_xticks(range(len(targets)))
    axes[-1].set_xticklabels(targets, rotation=35, ha="right", fontsize=7.5)
    axes[-1].set_xlabel(xlabel or target)

    handles = [
        Line2D([0], [0], marker="o", linestyle="", color=pass_color, markersize=5,
               label=f"< {threshold:g} (pass)"),
        Line2D([0], [0], marker="o", linestyle="", color=fail_color, markersize=5,
               label=f"≥ {threshold:g} (fail)"),
        Line2D([0], [0], marker="D", linestyle="", markerfacecolor="white",
               markeredgecolor="#333333", markersize=5, label="per-target mean"),
    ]
    legend = axes[0].legend(handles=handles, loc="upper left", bbox_to_anchor=(1.02, 1),
                             fontsize=7, frameon=True)
    legend.get_frame().set_linewidth(0.4)

    fig.supylabel(ylabel or value, fontsize=8)
    if title:
        fig.suptitle(title)
    fig.tight_layout(rect=(0.0, 0.0, 0.86, 0.96 if title else 1.0))
    return fig


def doppelganger_threshold_dotplot(df, target, method, value, threshold=0.35,
                                    sort_by_mean=True, point_size=42, palette=None,
                                    figsize=(4.3, 3.2), title="", xlabel="", ylabel=""):
    """Single-panel Cleveland dot plot for a main figure: one row per method,
    one dot per target (its mean score), connected by a thin range line, a
    tick mark for the method's overall mean, and its molecule-level pass
    rate folded into the row label — against a pass/fail threshold. Full
    per-molecule, per-target detail belongs in the facet/strip version
    (supplementary)."""
    _require(target and method and value, "Choose a Target, Method, and Value column.")
    d = df[[target, method, value]].dropna().copy()
    d[target] = d[target].astype(str)
    d[method] = d[method].astype(str)
    _require(len(d) >= 1, "No complete rows to plot.")

    summary = d.groupby([method, target], as_index=False)[value].mean()
    method_mean = summary.groupby(method)[value].mean()
    pass_rate = d.groupby(method)[value].apply(lambda s: (s < threshold).mean() * 100)
    methods = method_mean.sort_values(ascending=not sort_by_mean).index.tolist()
    if sort_by_mean:
        methods = methods[::-1]
    y_pos = {m: i for i, m in enumerate(methods)}

    pass_color, fail_color = (palette[0], palette[1]) if palette and len(palette) >= 2 else ("#009E73", "#D55E00")

    x_min, x_max = float(summary[value].min()), float(summary[value].max())
    span = (x_max - x_min) or 1.0
    pad = span * 0.18
    x_left, x_right = max(0.0, x_min - pad), x_max + pad

    fig, ax = _new_fig(figsize)
    ax.axvspan(x_left, threshold, color=pass_color, alpha=0.07, zorder=0)
    ax.axvspan(threshold, x_right, color=fail_color, alpha=0.06, zorder=0)
    ax.axvline(threshold, color="#444444", linewidth=0.9, linestyle="--", zorder=1)

    for m in methods:
        rows = summary[summary[method] == m]
        y = y_pos[m]
        ax.plot([rows[value].min(), rows[value].max()], [y, y], color="#bbbbbb", linewidth=1.3, zorder=1)
        colors = np.where(rows[value] < threshold, pass_color, fail_color)
        ax.scatter(rows[value], [y] * len(rows), s=point_size, c=colors, edgecolor="white",
                   linewidth=0.6, zorder=2)
        ax.scatter(method_mean[m], y, marker="|", s=point_size * 4.5, color="#222222",
                   linewidth=1.6, zorder=3)

    ax.set_yticks(range(len(methods)))
    ax.set_yticklabels([f"{m}  ({pass_rate[m]:.0f}% pass)" for m in methods])
    ax.set_xlim(x_left, x_right)
    ax.set_ylim(-0.6, len(methods) - 0.4)
    ax.set_xlabel(xlabel or value)
    ax.set_ylabel(ylabel or method)

    handles = [
        Line2D([0], [0], marker="o", linestyle="", color=pass_color, markersize=5,
               label=f"target < {threshold:g}"),
        Line2D([0], [0], marker="o", linestyle="", color=fail_color, markersize=5,
               label=f"target ≥ {threshold:g}"),
        Line2D([0], [0], marker="|", linestyle="", color="#222222", markersize=8,
               label="method mean"),
    ]
    legend = ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=7, frameon=True)
    legend.get_frame().set_linewidth(0.4)

    if title:
        ax.set_title(title)
    finalize_axes(ax, legend_outside=False)
    fig.tight_layout()
    return fig


def _compute_log_auc(fpr, tpr, min_fpr, x_max=1.0):
    """Random-corrected LogAUC (x100) on the FPR interval [min_fpr, x_max].

    Matches the lab's benchmarking script (BenchmarkMetrics.calculate_log_auc):
    for each pair of consecutive ROC points, the area under the line through
    them is integrated analytically against d(ln x) (exact area under a
    piecewise-linear-in-x curve plotted on a log-x axis), then normalized by
    the log-width of the interval and corrected by subtracting the area a
    random classifier would have on that same log-x axis (which is not 0.5,
    since a straight diagonal is no longer straight once x is log-scaled).
    fpr/tpr must be monotonic non-decreasing, starting at (0, 0) and ending
    at (1, 1)."""
    x, y = np.asarray(fpr, dtype=float), np.asarray(tpr, dtype=float)
    x_min = min_fpr

    mask = (x >= x_min) & (x <= x_max)
    x_filtered, y_filtered = x[mask], y[mask]

    if len(x_filtered) == 0:
        idx = np.searchsorted(x, x_min)
        y_min = np.interp(x_min, x[idx - 1:idx + 1], y[idx - 1:idx + 1])
        y_max = np.interp(x_max, x, y)
        x_filtered = np.array([x_min, x_max])
        y_filtered = np.array([y_min, y_max])
    else:
        if x_filtered[0] > x_min:
            idx = np.searchsorted(x, x_min)
            if 0 < idx < len(x):
                y_min = np.interp(x_min, x[idx - 1:idx + 1], y[idx - 1:idx + 1])
                x_filtered = np.concatenate([[x_min], x_filtered])
                y_filtered = np.concatenate([[y_min], y_filtered])
        if x_filtered[-1] < x_max:
            y_max = np.interp(x_max, x, y)
            x_filtered = np.concatenate([x_filtered, [x_max]])
            y_filtered = np.concatenate([y_filtered, [y_max]])

    area = 0.0
    for i in range(1, len(x_filtered)):
        x0, x1 = x_filtered[i - 1], x_filtered[i]
        y0, y1 = y_filtered[i - 1], y_filtered[i]
        if abs(x1 - x0) < 1e-12:
            continue
        m = (y1 - y0) / (x1 - x0)
        b = y1 - m * x1
        area += m * (x1 - x0) + b * (np.log(x1) - np.log(x0))

    area_normalized = area / np.log(x_max / x_min)
    random_logauc = (x_max - x_min) / np.log(x_max / x_min)
    return float((area_normalized - random_logauc) * 100.0)


def _logauc_for_subset(sub, score, class_col, active_label, higher_is_better, min_fpr, x_max=1.0):
    """LogAUC for one subset of rows (one Set, or a leave-one-out remainder).
    Returns None if the subset doesn't contain both classes."""
    is_active = (sub[class_col] == active_label).to_numpy()
    n_act, n_dec = int(is_active.sum()), int((~is_active).sum())
    if n_act == 0 or n_dec == 0:
        return None
    scores = sub[score].to_numpy(dtype=float)
    order = np.argsort(scores)[::-1] if higher_is_better else np.argsort(scores)
    is_active_sorted = is_active[order]
    tpr = np.concatenate([[0.0], np.cumsum(is_active_sorted) / n_act])
    fpr = np.concatenate([[0.0], np.cumsum(~is_active_sorted) / n_dec])
    return _compute_log_auc(fpr, tpr, min_fpr, x_max)


def _bin_curve_points(fpr, tpr, n_bins):
    """Downsample a ranked ROC curve to at most n_bins points, evenly spaced
    by rank index (same binning scheme as the lab's enrich.py roc()/enrich()
    functions: binsize = n // n_bins, keep every binsize-th point plus the
    final one). Purely a display thing — large-N curves get the same chunky,
    visibly-stepped look as small-N ones instead of looking artificially
    smooth; LogAUC/AUC should always be computed from the full-resolution
    curve, never this binned one."""
    n = len(fpr)
    if not n_bins or n <= n_bins:
        return fpr, tpr
    binsize = max(1, n // n_bins)
    idx = list(range(0, n, binsize))
    if idx[-1] != n - 1:
        idx.append(n - 1)
    return fpr[idx], tpr[idx]


def logauc_overlay(df, score, class_col, set_col, active_label=None, decoy_label=None,
                    higher_is_better=False, min_fpr=0.001, show_counts_in_legend=True,
                    x_scale="log", axis_units="fraction", max_curve_points=150, palette=None,
                    figsize=(4.4, 4.0), title="", xlabel="", ylabel=""):
    """Enrichment curve: one line per Set (e.g. baseline vs optimized) plus a
    dotted random-classifier reference, all in a single legend box (no
    separate stats annotation) — each Set's label includes its #actives/
    #decoys, and the FPR cutoff used for LogAUC is appended as its own
    legend entry. x_scale picks "log" (classic linear-log ROC plot, x-axis
    floored at min_fpr) or "linear" (plain 0-100% / 0-1 axes, no floor).
    axis_units picks "fraction" (0-1) or "percent" (0-100%) for both axes.
    max_curve_points caps how many points are drawn per curve (evenly spaced
    by rank, like the lab's enrich.py binning) so a large-N curve shows the
    same chunky staircase as a small-N one instead of looking smooth — set
    to None/0 to always plot full resolution. LogAUC itself is always
    computed from the full-resolution curve regardless of display (random-
    corrected x100, matching BenchmarkMetrics.calculate_log_auc)."""
    _require(score and class_col and set_col, "Choose a Score, Class, and Set column.")
    d = df[[score, class_col, set_col]].dropna().copy()
    _require(len(d) >= 1, "No rows to plot.")
    d[class_col] = d[class_col].astype(str)
    d[set_col] = d[set_col].astype(str)

    uniq_classes = d[class_col].unique().tolist()
    _require(len(uniq_classes) == 2, f"Class column must have exactly two values (found {uniq_classes}).")
    if active_label is None:
        active_label = next((c for c in uniq_classes if "active" in c.lower()), uniq_classes[0])
    decoy_label = decoy_label or next(c for c in uniq_classes if c != active_label)

    sets = sorted(d[set_col].unique())
    colors = palette or ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000", "#F0E442"]
    is_percent = axis_units == "percent"
    unit_scale = 100.0 if is_percent else 1.0
    is_log = x_scale == "log"

    fig, ax = _new_fig(figsize)
    for i, s in enumerate(sets):
        sub = d[d[set_col] == s]
        is_active = (sub[class_col] == active_label).to_numpy()
        scores = sub[score].to_numpy(dtype=float)
        order = np.argsort(scores)[::-1] if higher_is_better else np.argsort(scores)
        is_active_sorted = is_active[order]
        n_act, n_dec = int(is_active_sorted.sum()), int((~is_active_sorted).sum())
        _require(n_act > 0 and n_dec > 0, f"Set '{s}' needs at least one '{active_label}' and one '{decoy_label}' row.")

        tpr = np.concatenate([[0.0], np.cumsum(is_active_sorted) / n_act])
        fpr = np.concatenate([[0.0], np.cumsum(~is_active_sorted) / n_dec])
        log_auc = _compute_log_auc(fpr, tpr, min_fpr)
        print(f"{s}: {n_act} actives, {n_dec} decoys, LogAUC={log_auc:.2f}")

        color = colors[i % len(colors)]
        disp_fpr, disp_tpr = _bin_curve_points(fpr, tpr, max_curve_points)
        plot_fpr = (np.clip(disp_fpr, min_fpr, 1.0) if is_log else disp_fpr) * unit_scale
        label = f"{s} ({n_act} actives, {n_dec} decoys)" if show_counts_in_legend else s
        ax.plot(plot_fpr, disp_tpr * unit_scale, color=color, linewidth=1.4, zorder=2, label=label)

    if is_log:
        ref_x = np.logspace(np.log10(min_fpr), 0, 200) * unit_scale
        ax.plot(ref_x, ref_x, color="#666666", linewidth=1.0, linestyle=":", zorder=1,
                label="Random classifier")
        ax.set_xscale("log")
        ax.set_xlim(min_fpr * unit_scale, unit_scale)
    else:
        ax.plot([0, unit_scale], [0, unit_scale], color="#666666", linewidth=1.0, linestyle=":",
                zorder=1, label="Random classifier")
        ax.set_xlim(0, unit_scale)

    ax.set_ylim(0, unit_scale * 1.02)
    if is_percent:
        default_xlabel, default_ylabel = "% of decoys accepted", "% of actives accepted"
    else:
        default_xlabel = "False positive rate (fraction of decoys accepted)"
        default_ylabel = "True positive rate (fraction of actives accepted)"
    ax.set_xlabel(xlabel or default_xlabel)
    ax.set_ylabel(ylabel or default_ylabel)
    ax.set_title(title or ("Linear-log ROC plot" if is_log else "ROC / enrichment plot"))

    handles, labels = ax.get_legend_handles_labels()
    if show_counts_in_legend:
        handles.append(Line2D([], [], linestyle="", label=""))
        labels.append(f"FPR cutoff: {min_fpr:.0e}")
    ax.legend(handles=handles, labels=labels, frameon=False, fontsize=7, loc="lower right")
    finalize_axes(ax, legend_outside=False)
    fig.tight_layout()
    return fig


def logauc_bootstrap_bar(df, score, class_col, set_col, active_id_col, active_label=None,
                          higher_is_better=False, min_fpr=0.001, ci=95.0,
                          show_value_labels=True, label_decimals=2, palette=None,
                          figsize=(4.0, 3.5), title="", xlabel="", ylabel=""):
    """LogAUC per Set with a leave-one-active-out confidence interval.

    One "round" per unique active (identified by active_id_col): that active's
    row and every decoy row sharing its active_id are removed, and LogAUC is
    recomputed on the remainder. Bar height is the mean LogAUC across rounds;
    error bars are the (ci)% percentile interval of the round distribution.
    Matches the lab's BenchmarkMetrics.bootstrap_log_auc (leave-one-active-
    group-out)."""
    _require(score and class_col and set_col and active_id_col,
              "Choose a Score, Class, Set, and Active ID column.")
    d = df[[score, class_col, set_col, active_id_col]].dropna(subset=[score, class_col, set_col]).copy()
    _require(len(d) >= 1, "No rows to plot.")
    d[class_col] = d[class_col].astype(str)
    d[set_col] = d[set_col].astype(str)
    d[active_id_col] = d[active_id_col].astype(str).str.strip()

    uniq_classes = d[class_col].unique().tolist()
    _require(len(uniq_classes) == 2, f"Class column must have exactly two values (found {uniq_classes}).")
    if active_label is None:
        active_label = next((c for c in uniq_classes if "active" in c.lower()), uniq_classes[0])

    sets = sorted(d[set_col].unique())
    colors = palette or ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000", "#F0E442"]

    means, lo_err, hi_err, n_rounds = [], [], [], []
    for s in sets:
        sub = d[d[set_col] == s]
        groups = sub[active_id_col].dropna().unique()
        _require(len(groups) > 0, f"Set '{s}' has no '{active_id_col}' groups to leave out.")

        round_values = []
        for g in groups:
            remainder = sub[sub[active_id_col] != g]
            val = _logauc_for_subset(remainder, score, class_col, active_label, higher_is_better, min_fpr)
            if val is not None:
                round_values.append(val)
        _require(len(round_values) > 0, f"Set '{s}' produced no valid leave-one-out rounds.")

        arr = np.asarray(round_values, dtype=float)
        mean_val = float(arr.mean())
        alpha = (100.0 - ci) / 2.0
        ci_low, ci_high = np.percentile(arr, [alpha, 100.0 - alpha])
        means.append(mean_val)
        lo_err.append(max(0.0, mean_val - ci_low))
        hi_err.append(max(0.0, ci_high - mean_val))
        n_rounds.append(len(round_values))

    fig, ax = _new_fig(figsize)
    x = np.arange(len(sets))
    bar_colors = [colors[i % len(colors)] for i in range(len(sets))]
    ax.bar(x, means, yerr=[lo_err, hi_err], capsize=3, color=bar_colors,
           edgecolor="black", linewidth=0.5, error_kw=dict(elinewidth=0.8, capthick=0.8))
    ax.set_xticks(x)
    ax.set_xticklabels([f"{s}\n(n={n})" for s, n in zip(sets, n_rounds)])
    ax.set_xlabel(xlabel or "")
    ax.set_ylabel(ylabel or f"LogAUC (mean ± {ci:.0f}% CI, leave-one-active-out)")
    ax.set_title(title or "LogAUC by set")

    if show_value_labels:
        for xi, m, lo, hi in zip(x, means, lo_err, hi_err):
            err = (lo + hi) / 2.0
            ax.text(
                xi, m + hi, f"{m:.{label_decimals}f} ± {err:.{label_decimals}f}",
                ha="center", va="bottom",
            )
        ax.margins(y=0.15)

    finalize_axes(ax, legend_outside=False)
    fig.tight_layout()
    return fig


def pairplot(df, columns=None, hue=None, palette=None, height=1.6, diag_kind="kde",
             title=""):
    cols = columns or df.select_dtypes(include=np.number).columns.tolist()
    _require(len(cols) >= 2, "Select at least two numeric columns for a pairplot.")
    use_cols = cols + ([hue] if hue and hue not in cols else [])
    grid = sns.pairplot(
        df[use_cols], vars=cols, hue=hue, palette=palette,
        height=height, diag_kind=diag_kind,
        plot_kws={"alpha": 0.75, "s": 15, "edgecolor": "white", "linewidth": 0.2},
    )
    for ax in grid.axes.flat:
        if ax is not None:
            sns.despine(ax=ax)
    if title:
        grid.fig.suptitle(title, y=1.02)
    return grid.fig


PLOT_REGISTRY = {
    "Scatter": {
        "func": scatter,
        "needs": ["x", "y"],
        "optional": ["hue", "size", "style"],
        "description": "Relationship between two numeric variables; optional regression line.",
    },
    "Line": {
        "func": line,
        "needs": ["x", "y"],
        "optional": ["hue"],
        "description": "Trend over an ordered/continuous X (e.g. time series).",
    },
    "Bar": {
        "func": bar,
        "needs": ["x", "y"],
        "optional": ["hue"],
        "description": "Summary statistic (mean/median) per category with error bars.",
    },
    "Box": {
        "func": box,
        "needs": ["x", "y"],
        "optional": ["hue"],
        "description": "Distribution per category: median, quartiles, outliers.",
    },
    "Violin": {
        "func": violin,
        "needs": ["x", "y"],
        "optional": ["hue"],
        "description": "Full distribution shape per category.",
    },
    "Histogram": {
        "func": histogram,
        "needs": ["x"],
        "optional": ["hue"],
        "description": "Frequency distribution of one numeric variable.",
    },
    "Density (KDE)": {
        "func": kde,
        "needs": ["x"],
        "optional": ["y", "hue"],
        "description": "Smoothed density; 1D or 2D (contour) if Y is also set.",
    },
    "Correlation heatmap": {
        "func": heatmap,
        "needs": ["columns"],
        "optional": [],
        "description": "Pairwise correlation matrix across selected numeric columns.",
    },
    "Pairplot": {
        "func": pairplot,
        "needs": ["columns"],
        "optional": ["hue"],
        "description": "Grid of pairwise scatter/histograms across numeric columns.",
    },
    "Settings heatmap": {
        "func": settings_heatmap,
        "needs": ["metric_columns"],
        "optional": ["label_columns"],
        "description": "Compare metrics (e.g. AUC, RMSE) across settings/configs, scaled per column.",
    },
    "Pivot heatmap": {
        "func": pivot_heatmap,
        "needs": ["x", "y", "value"],
        "optional": [],
        "description": "Grid of one numeric value across two categorical variables — e.g. find the best combination of two settings.",
    },
    "Model comparison (stats)": {
        "func": model_significance,
        "needs": ["group", "value"],
        "optional": ["pair_id"],
        "description": "Pairwise statistical significance between models/groups — p-value matrix with significance stars.",
    },
    "Critical Difference Diagram": {
        "func": critical_difference_diagram,
        "needs": ["group", "value", "pair_id"],
        "optional": [],
        "description": "Average ranks across datasets with Friedman + Nemenyi test — groups models that are not significantly different.",
    },
    "Dumbbell / Gap plot": {
        "func": dumbbell,
        "needs": ["category", "value_start", "value_end"],
        "optional": [],
        "description": "Two paired metrics per category connected by a line — highlights where they diverge (good on one, bad on the other).",
    },
    "Slopegraph": {
        "func": slopegraph,
        "needs": ["category", "value_start", "value_end"],
        "optional": [],
        "description": "Two parallel axes connected by a line per category — reads as trajectories, good when the two metrics aren't a true before/after.",
    },
    "Dumbbell (grouped)": {
        "func": dumbbell_grouped,
        "needs": ["category", "value_start", "value_end", "group"],
        "optional": [],
        "description": "Dumbbell plot colored by a group column (e.g. method) — see which categories share a treatment, even when they appear under different categories.",
    },
    "Doppelganger threshold strip": {
        "func": doppelganger_threshold_strip,
        "needs": ["target", "method", "value"],
        "optional": [],
        "description": "Detailed/supplementary: one row per method, per-molecule scores jittered by target against a pass/fail threshold.",
    },
    "Doppelganger threshold dot plot": {
        "func": doppelganger_threshold_dotplot,
        "needs": ["target", "method", "value"],
        "optional": [],
        "description": "Single-panel main-figure version: one row per method, one dot per target's mean score, against a pass/fail threshold — compact summary of the strip plot above.",
    },
    "LogAUC overlay": {
        "func": logauc_overlay,
        "needs": ["score", "class_col", "set_col"],
        "optional": [],
        "description": "Semi-log ROC enrichment curve, one per Set (e.g. baseline vs optimized), with the log-scaled AUC in the legend — standard virtual-screening diagnostic.",
    },
    "LogAUC bootstrap bar": {
        "func": logauc_bootstrap_bar,
        "needs": ["score", "class_col", "set_col", "active_id_col"],
        "optional": [],
        "description": "Bar plot of LogAUC per Set with a leave-one-active-out confidence interval (drop one active + its decoys, recompute, repeat for every active).",
    },
}
