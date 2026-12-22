"""
Coupling of the rhizosphere to the field soil: how closely does the rhizosphere
community follow the field soil of the same plot, and does this differ between
fungi and bacteria?

Field soil and rhizosphere samples of the same plots (all years and crops with
both habitats) are paired. Each rhizosphere genus is predicted from the paired
field soil sample, by the same genus (linear regression) and by the whole field
soil community (multi-output random forest), with leave-one-block-out
cross-validation. All samples are rarefied together; genera present in at least
MIN_PREVALENCE of the samples of both habitats are used, mCLR-transformed.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import false_discovery_control, spearmanr
from sklearn.ensemble import RandomForestRegressor

from _preparation import (
    common_preparation,
    filter_prevalence,
    mclr,
    paired_samples,
    rarefied_taxa_table,
    relative_abundances,
)
from _settings import (
    FIGURE_STYLE,
    FIGURE_WIDTH,
    KINGDOM_COLORS,
    KINGDOMS,
    MIN_PREVALENCE,
    SEED,
    TAXONOMY,
)
from _utils import center

N_TREES = 500


def slope(x, y):
    # Per column of centered data
    return (x * y).sum(axis=0) / (x**2).sum(axis=0)


def coupling(df, n_permutations=9999):
    """
    Predict each rhizosphere genus from the field soil sample of the same plot.

    Two levels: within year x crop (`Group`), and within year x crop x
    treatment (`Cell`, only the plot-to-plot variation between blocks is left).
    Leave-one-block-out cross-validation; R2 is relative to predicting the
    training mean of the group or cell.

    Models: `same_genus` (linear regression on the same genus in the field soil)
    and `community` (random forest on all field soil genera). For `same_genus`,
    the field soil samples are permuted between plots of the same group or cell
    (see `exchangeable`); `p_<level>` is the share of permutations with an R2 at
    least as high as observed, and `q_<level>` its Benjamini-Hochberg correction
    for the number of genera. `slope_<level>` is the slope over all plots. Only a
    positive slope means that a genus follows the field soil.
    """
    fs_abundances, rh_abundances, plots = paired_samples(df)
    taxa = filter_prevalence(fs_abundances, MIN_PREVALENCE).columns.intersection(
        filter_prevalence(rh_abundances, MIN_PREVALENCE).columns
    )
    field_soil = mclr(fs_abundances[taxa]).to_numpy()
    rhizosphere = mclr(rh_abundances[taxa]).to_numpy()
    blocks = plots["Block"].to_numpy()
    levels = {
        "group": plots["Group"].to_numpy(),
        "cell": (plots["Group"] + " " + plots["Treatment"]).to_numpy(),
    }
    rng = np.random.default_rng(SEED)

    def folds(key):
        # Per block: training plots and the matrix that centers on their means
        for block in np.unique(blocks):
            train = blocks != block
            yield train, center(np.eye(len(key)), key, train)[0]

    def exchangeable(level):
        # Rows (beneficials x plots) of the plots that swap field soil samples.
        # Grain maize has two plots per treatment and block, which only swap
        # within the block. Samples with and without BMs of a plot stay together.
        columns = ["Experimental_Year", "Crop", "Maize_Block"]
        if level == "cell":
            columns.append("Treatment")
        maize_block = plots["Block"].where(plots["Crop"] == "Grain maize", "")
        for _, members in plots.assign(Maize_Block=maize_block).groupby(columns):
            rows = members.sort_values(["Beneficial", "Treatment", "Replicate"]).index
            yield rows.to_numpy().reshape(members["Beneficial"].nunique(), -1)

    def same_genus(folds, field_soil):
        sse, sse_baseline = np.zeros(len(taxa)), np.zeros(len(taxa))
        for train, centering in folds:
            rh_centered = centering @ rhizosphere
            fs_centered = centering @ field_soil
            prediction = fs_centered[~train] * slope(
                fs_centered[train], rh_centered[train]
            )
            sse += ((rh_centered[~train] - prediction) ** 2).sum(axis=0)
            sse_baseline += (rh_centered[~train] ** 2).sum(axis=0)
        return 1 - sse / sse_baseline

    def community(key):
        sse, sse_baseline = np.zeros(len(taxa)), np.zeros(len(taxa))
        for block in np.unique(blocks):
            train, test = blocks != block, blocks == block
            rh_centered, _ = center(rhizosphere, key, train)
            fs_centered, _ = center(field_soil, key, train)
            model = RandomForestRegressor(
                n_estimators=N_TREES,
                min_samples_leaf=3,
                max_features=0.33,
                random_state=SEED,
                n_jobs=-1,
            )
            prediction = model.fit(fs_centered[train], rh_centered[train]).predict(
                fs_centered[test]
            )
            sse += ((rh_centered[test] - prediction) ** 2).sum(axis=0)
            sse_baseline += (rh_centered[test] ** 2).sum(axis=0)
        return 1 - sse / sse_baseline

    result = pd.DataFrame(index=taxa)
    for level, key in levels.items():
        level_folds = list(folds(key))
        observed = same_genus(level_folds, field_soil)
        result[f"same_genus_{level}"] = observed
        every = np.full(len(key), True)
        result[f"slope_{level}"] = slope(
            center(field_soil, key, every)[0], center(rhizosphere, key, every)[0]
        )
        swaps = list(exchangeable(level))
        null = np.empty((n_permutations, len(taxa)))
        for permutation in null:
            order = np.arange(len(key))
            for rows in swaps:
                order[rows] = rows[:, rng.permutation(rows.shape[1])]
            permutation[:] = same_genus(level_folds, field_soil[order])
        result[f"null_{level}"] = np.median(null, axis=0)
        p_values = (1 + (null >= observed).sum(axis=0)) / (1 + n_permutations)
        result[f"p_{level}"] = p_values
        result[f"q_{level}"] = false_discovery_control(p_values)
        result[f"community_{level}"] = community(key)
    # Rhizosphere enrichment: mean paired difference RH - FS (mCLR)
    result["rh_enrichment"] = (rhizosphere - field_soil).mean(axis=0)
    result["rh_prevalence"] = (rh_abundances[taxa] > 0).mean().to_numpy()
    return result.sort_values("same_genus_cell", ascending=False), len(plots)


def plot_coupling(results, path="FigML3_coupling.pdf"):
    columns = [
        ("same_genus_group", "null_group", "Same genus,\nwithin year $\\times$ crop"),
        (
            "community_group",
            None,
            "Field soil community (RF),\nwithin year $\\times$ crop",
        ),
        ("same_genus_cell", "null_cell", "Same genus,\nwithin treatment"),
        ("community_cell", None, "Field soil community (RF),\nwithin treatment"),
    ]
    fig, ax = plt.subplots(figsize=(FIGURE_WIDTH, 0.4 * FIGURE_WIDTH))
    width = 0.35
    for kingdom_index, (kingdom, (kingdom_result, _)) in enumerate(results.items()):
        data = [kingdom_result[column].clip(lower=-0.5) for column, _, _ in columns]
        positions = np.arange(len(columns)) + (kingdom_index - 0.5) * width
        ax.boxplot(
            data,
            positions=positions,
            widths=width * 0.8,
            patch_artist=True,
            showfliers=False,
            boxprops={"facecolor": to_rgba(KINGDOM_COLORS[kingdom], 0.6)},
            medianprops={"color": "black"},
        )
        for position, (_, null, _) in zip(positions, columns):
            if null:
                ax.hlines(
                    kingdom_result[null].median(),
                    position - 0.4 * width,
                    position + 0.4 * width,
                    colors="black",
                    linestyles=":",
                    linewidth=1.2,
                )
    ax.axhline(0, color="0.5", linewidth=0.6)
    ax.set_xticks(range(len(columns)), [label for _, _, label in columns])
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("Out-of-sample $R^2$ per rhizosphere genus")
    fig.legend(
        handles=[
            Patch(facecolor=to_rgba(color, 0.6), edgecolor="black", label=kingdom)
            for kingdom, color in KINGDOM_COLORS.items()
        ]
        + [
            Line2D(
                [],
                [],
                color="black",
                linestyle=":",
                linewidth=1.2,
                label="Median after permuting the plots",
            )
        ],
        loc="outside lower center",
        ncols=len(KINGDOM_COLORS) + 1,
    )
    fig.savefig(path)
    plt.close(fig)


def main():
    print("------------")
    print("| COUPLING |")
    print("------------")

    plt.rcParams.update(FIGURE_STYLE)

    results = {}
    for kingdom in KINGDOMS:
        df = relative_abundances(
            rarefied_taxa_table(common_preparation(kingdom), TAXONOMY)
        )
        results[kingdom] = coupling(df)
        kingdom_result, n_plots = results[kingdom]
        print(f"\n{kingdom}: {n_plots} paired plots, {len(kingdom_result)} genera")
        print("Median R2:")
        print(
            kingdom_result.filter(regex="same_genus|null|community")
            .median()
            .round(3)
            .to_string()
        )
        positive = kingdom_result.filter(regex="same_genus|community") > 0
        significant = kingdom_result.filter(regex="^[pq]_") < 0.05
        for level in ("group", "cell"):
            follows = kingdom_result[f"slope_{level}"] > 0
            positive[f"same_genus_{level}"] &= follows
            significant[[f"p_{level}", f"q_{level}"]] &= follows.to_numpy()[:, None]
        print("Share of genera with R2 > 0 (same genus: and a positive slope):")
        print(positive.mean().round(3).to_string())
        print("Genera with p < 0.05 or corrected q < 0.05, and a positive slope:")
        print(significant.sum().to_string())
        print(kingdom_result.head(10).round(3).to_string())
        rho = spearmanr(
            kingdom_result["same_genus_group"], kingdom_result["rh_enrichment"]
        )[0]
        print(f"Spearman(coupling, RH enrichment) = {rho:.2f}")

    with pd.ExcelWriter("coupling.xlsx") as writer:
        for kingdom in KINGDOMS:
            results[kingdom][0].to_excel(writer, sheet_name=kingdom)

    plot_coupling(results)


if __name__ == "__main__":
    main()
