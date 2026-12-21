"""
Rhizosphere recruitment: how much of the rhizosphere community is recruited
from the field soil of the same plot, and does this differ between fungi and
bacteria?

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
from scipy.stats import spearmanr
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


def recruitment(df, n_permutations=99):
    """
    Predict each rhizosphere genus from the field soil sample of the same plot.

    Two levels: within year x crop (`Group`), and within year x crop x
    treatment (`Cell`, only the plot-to-plot variation between blocks is left).
    Leave-one-block-out cross-validation; R2 is relative to predicting the
    training mean of the group or cell.

    Models: `same_genus` (linear regression on the same genus in the field
    soil) at both levels, `community` (random forest on all field soil genera)
    at the group level. For `same_genus`, the field soil samples are permuted
    between plots of the same group or cell; `p_<level>` is the share of
    permutations with an R2 at least as high as observed.
    """
    fs_abundances, rh_abundances, plots = paired_samples(df)
    taxa = filter_prevalence(fs_abundances, MIN_PREVALENCE).columns.intersection(
        filter_prevalence(rh_abundances, MIN_PREVALENCE).columns
    )
    field_soil = mclr(fs_abundances[taxa]).to_numpy()
    rhizosphere = mclr(rh_abundances[taxa]).to_numpy()
    blocks = plots["Replicate"].to_numpy()
    levels = {
        "group": plots["Group"].to_numpy(),
        "cell": (plots["Group"] + " " + plots["Treatment"]).to_numpy(),
    }
    rng = np.random.default_rng(SEED)

    def same_genus(key, field_soil):
        sse, sse_baseline = np.zeros(len(taxa)), np.zeros(len(taxa))
        for block in np.unique(blocks):
            train, test = blocks != block, blocks == block
            rh_centered, _ = center(rhizosphere, key, train)
            fs_centered, _ = center(field_soil, key, train)
            slope = (fs_centered[train] * rh_centered[train]).sum(axis=0) / (
                fs_centered[train] ** 2
            ).sum(axis=0)
            sse += ((rh_centered[test] - slope * fs_centered[test]) ** 2).sum(axis=0)
            sse_baseline += (rh_centered[test] ** 2).sum(axis=0)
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
        observed = same_genus(key, field_soil)
        result[f"same_genus_{level}"] = observed
        null = []
        for _ in range(n_permutations):
            order = np.arange(len(key))
            for value in np.unique(key):
                members = np.where(key == value)[0]
                order[members] = rng.permutation(members)
            null.append(same_genus(key, field_soil[order]))
        result[f"null_{level}"] = np.median(null, axis=0)
        result[f"p_{level}"] = (1 + (np.array(null) >= observed).sum(axis=0)) / (
            1 + n_permutations
        )
    result["community_group"] = community(levels["group"])
    # Rhizosphere enrichment: mean paired difference RH - FS (mCLR)
    result["rh_enrichment"] = (rhizosphere - field_soil).mean(axis=0)
    result["rh_prevalence"] = (rh_abundances[taxa] > 0).mean().to_numpy()
    return result.sort_values("same_genus_cell", ascending=False), len(plots)


def plot_recruitment(results, path="FigML3_recruitment.pdf"):
    columns = [
        ("same_genus_group", "null_group", "Same genus,\nwithin year $\\times$ crop"),
        (
            "community_group",
            None,
            "Field soil community (RF),\nwithin year $\\times$ crop",
        ),
        ("same_genus_cell", "null_cell", "Same genus,\nwithin treatment"),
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
    print("---------------")
    print("| RECRUITMENT |")
    print("---------------")

    plt.rcParams.update(FIGURE_STYLE)

    results = {}
    for kingdom in KINGDOMS:
        df = relative_abundances(
            rarefied_taxa_table(common_preparation(kingdom), TAXONOMY)
        )
        results[kingdom] = recruitment(df)
        kingdom_result, n_plots = results[kingdom]
        print(f"\n{kingdom}: {n_plots} paired plots, {len(kingdom_result)} genera")
        print("Median R2:")
        print(
            kingdom_result.filter(regex="same_genus|null|community")
            .median()
            .round(3)
            .to_string()
        )
        print("Share of genera with R2 > 0:")
        print(
            (kingdom_result.filter(regex="same_genus|community") > 0)
            .mean()
            .round(3)
            .to_string()
        )
        print("Share of genera with permutation p < 0.05:")
        print((kingdom_result.filter(regex="^p_") < 0.05).mean().round(3).to_string())
        print(kingdom_result.head(10).round(3).to_string())
        rho = spearmanr(
            kingdom_result["same_genus_group"], kingdom_result["rh_enrichment"]
        )[0]
        print(f"Spearman(coupling, RH enrichment) = {rho:.2f}")

    with pd.ExcelWriter("recruitment.xlsx") as writer:
        for kingdom in KINGDOMS:
            results[kingdom][0].to_excel(writer, sheet_name=kingdom)

    plot_recruitment(results)


if __name__ == "__main__":
    main()
