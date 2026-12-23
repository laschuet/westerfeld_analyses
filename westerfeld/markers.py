import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from _preparation import (
    common_preparation,
    filter_prevalence,
    mclr,
    rarefied_taxa_table,
    relative_abundances,
    sample_groups,
)
from _settings import (
    CROP_LABELS,
    CROPS,
    FIGURE_STYLE,
    FIGURE_WIDTH,
    HABITAT_COLORS,
    HABITAT_FACES,
    HABITAT_HATCHES,
    HABITAT_NAMES,
    KINGDOMS,
    MIN_GROUP_SIZE,
    MIN_PREVALENCE,
    SEED,
    TAXONOMY,
    YEARS,
)
from _utils import genus_name, panel_labels, shap_direction, tex, tree_shap

N_TREES = 500


def markers(df, top=20):
    """
    Train a habitat classifier on the paper's samples (YEARS, CROPS) and test it
    on every other year x crop group.

    Returns
    -------
    transfer : DataFrame
        Per test group: sample counts, ROC AUC (if both habitats), balanced
        accuracy and median predicted rhizosphere probability per habitat.
    signature : DataFrame
        Genera by mean |SHAP| on the training samples: direction (RH or FS
        marker, empty for genera the forest never uses), rank in each test group
        and whether the genus is in the top `top` and shifts in the same direction
        in every test group.
    probabilities : DataFrame
        Predicted rhizosphere probability of every test sample.
    """
    metadata = sample_groups(df)
    y = (metadata["Habitat"] == "Rhizosphere").to_numpy().astype(int)
    train = (
        metadata["Experimental_Year"].isin(np.atleast_1d(YEARS))
        & metadata["Crop"].isin(CROPS)
    ).to_numpy()
    taxa = filter_prevalence(df[train], MIN_PREVALENCE).columns
    X = mclr(df[taxa]).to_numpy()

    model = RandomForestClassifier(n_estimators=N_TREES, random_state=SEED, n_jobs=-1)
    model.fit(X[train], y[train])
    p_rh = model.predict_proba(X)[:, 1]
    shap_values = tree_shap(model, X)

    rows, ranks, same_shift = [], {}, {}
    direction = shap_direction(X[train], shap_values[train])
    for group in metadata.loc[~train, "Group"].unique():
        test = ~train & (metadata["Group"] == group).to_numpy()
        if test.sum() < MIN_GROUP_SIZE:
            continue
        both_habitats = len(np.unique(y[test])) == 2
        rows.append(
            {
                "group": group,
                "n_FS": int((y[test] == 0).sum()),
                "n_RH": int((y[test] == 1).sum()),
                "auc": roc_auc_score(y[test], p_rh[test]) if both_habitats else np.nan,
                "balanced_accuracy": balanced_accuracy_score(y[test], p_rh[test] > 0.5)
                if both_habitats
                else np.nan,
                "accuracy": ((p_rh[test] > 0.5) == y[test]).mean(),
                "median_p_FS": np.median(p_rh[test][y[test] == 0]),
                "median_p_RH": np.median(p_rh[test][y[test] == 1])
                if both_habitats
                else np.nan,
            }
        )
        importance = np.abs(shap_values[test]).mean(axis=0)
        ranks[group] = pd.Series(importance, taxa).rank(ascending=False)
        if both_habitats:
            shift = X[test][y[test] == 1].mean(axis=0) - X[test][y[test] == 0].mean(
                axis=0
            )
            same_shift[group] = np.sign(shift) == direction

    rows.insert(
        0,
        {
            "group": "training",
            "n_FS": int((y[train] == 0).sum()),
            "n_RH": int((y[train] == 1).sum()),
        },
    )
    signature = pd.DataFrame(
        {
            "mean_abs_shap": np.abs(shap_values[train]).mean(axis=0),
            "marker": pd.Series(direction, taxa).map({1: "RH", -1: "FS"}),
        },
        index=taxa,
    )
    signature = signature.join(pd.DataFrame(ranks).add_prefix("rank "))
    signature["top_in_all_groups"] = (pd.DataFrame(ranks) <= top).all(axis=1)
    signature["same_shift_in_all_groups"] = pd.DataFrame(same_shift, index=taxa).all(
        axis=1
    )
    signature = signature.sort_values("mean_abs_shap", ascending=False)

    probabilities = metadata.loc[~train, ["Group", "Habitat"]].assign(p_RH=p_rh[~train])
    return pd.DataFrame(rows), signature, probabilities


def plot_habitat_transfer(probabilities, transfer, path="markers_transfer.pdf"):
    # Each panel as wide as its number of test groups
    fig, axes = plt.subplots(
        1,
        len(probabilities),
        figsize=(FIGURE_WIDTH, 0.42 * FIGURE_WIDTH),
        width_ratios=[
            (table["group"] != "training").sum() for table in transfer.values()
        ],
        sharey=True,
        squeeze=False,
    )
    rng = np.random.default_rng(SEED)
    for ax, (kingdom, kingdom_probabilities) in zip(axes[0], probabilities.items()):
        groups = [group for group in transfer[kingdom]["group"] if group != "training"]
        for position, group in enumerate(groups):
            for habitat, offset in [("Field_Soil", -0.18), ("Rhizosphere", 0.18)]:
                p_rh = kingdom_probabilities.loc[
                    (kingdom_probabilities["Group"] == group)
                    & (kingdom_probabilities["Habitat"] == habitat),
                    "p_RH",
                ]
                ax.scatter(
                    position + offset + rng.uniform(-0.08, 0.08, len(p_rh)),
                    p_rh,
                    s=8,
                    color=HABITAT_FACES[habitat],
                    edgecolors=HABITAT_COLORS[habitat],
                    linewidths=0.6,
                )
            auc = transfer[kingdom].set_index("group").loc[group, "auc"]
            if not np.isnan(auc):
                ax.text(position, 1.07, f"{auc:.3f}", ha="center", va="center")
        # Row label of the AUC values, left of the axes
        ax.text(
            -0.01,
            1.07,
            "AUC",
            transform=ax.get_yaxis_transform(),
            ha="right",
            va="center",
        )
        ax.axhline(0.5, color="0.5", linestyle="--", linewidth=0.6)
        labels = [group.removesuffix(" Control") for group in groups]
        for crop, short in CROP_LABELS.items():
            labels = [label.replace(crop, short) for label in labels]
        ax.set_xticks(
            range(len(groups)), [tex(label).replace(" ", "\n") for label in labels]
        )
        ax.tick_params(axis="x", length=0)
        ax.set_ylim(-0.03, 1.12)
        ax.set_yticks(np.linspace(0, 1, 6))
    axes[0, 0].set_ylabel("Predicted probability of rhizosphere")
    panel_labels(axes, probabilities)
    fig.legend(
        handles=[
            Line2D(
                [],
                [],
                marker="o",
                linestyle="none",
                color=color,
                markerfacecolor=HABITAT_FACES[habitat],
                label=HABITAT_NAMES[habitat],
            )
            for habitat, color in HABITAT_COLORS.items()
        ],
        loc="outside lower center",
        ncols=len(HABITAT_COLORS),
    )
    fig.savefig(path)
    plt.close(fig)


def genus_label(genus, conserved):
    """Genus name, in two lines if long, with an asterisk if conserved."""
    parts = genus.split("-")
    middle = len(parts) // 2
    lines = (
        [genus]
        if len(genus) <= 30 or "_gen" in genus
        else ["-".join(parts[:middle]) + "-", "-".join(parts[middle:])]
    )
    return "\n".join(genus_name(line) for line in lines) + (" *" if conserved else "")


def plot_habitat_signature(signatures, top=15, path="markers_signature.pdf"):
    fig, axes = plt.subplots(
        1, len(signatures), figsize=(FIGURE_WIDTH, 0.6 * FIGURE_WIDTH), squeeze=False
    )
    for ax, (kingdom, signature) in zip(axes[0], signatures.items()):
        signature = signature.head(top).iloc[::-1]
        habitats = signature["marker"].map({"FS": "Field_Soil", "RH": "Rhizosphere"})
        ax.barh(
            range(len(signature)),
            signature["mean_abs_shap"],
            color=habitats.map(HABITAT_COLORS),
            hatch=habitats.map(HABITAT_HATCHES),
            edgecolor="white",
            linewidth=0,
        )
        conserved = (
            signature["top_in_all_groups"] & signature["same_shift_in_all_groups"]
        )
        ax.set_yticks(
            range(len(signature)),
            [
                genus_label(genus, is_conserved)
                for genus, is_conserved in zip(signature.index, conserved)
            ],
        )
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel(r"Mean $|\mathrm{SHAP}|$ value (training samples)")
    panel_labels(axes, signatures)
    fig.legend(
        handles=[
            Patch(
                facecolor=color,
                hatch=HABITAT_HATCHES[habitat],
                edgecolor="white",
                linewidth=0,
                label=f"Points to {HABITAT_NAMES[habitat].lower()}",
            )
            for habitat, color in HABITAT_COLORS.items()
        ]
        + [Line2D([], [], linestyle="none", label="* Conserved marker")],
        loc="outside lower center",
        ncols=len(HABITAT_COLORS) + 1,
    )
    fig.savefig(path)
    plt.close(fig)


def main():
    print("-----------")
    print("| MARKERS |")
    print("-----------")

    plt.rcParams.update(FIGURE_STYLE)

    transfer, signatures, probabilities = {}, {}, {}
    for kingdom in KINGDOMS:
        df = relative_abundances(
            rarefied_taxa_table(common_preparation(kingdom), TAXONOMY)
        )
        print(f"\n{kingdom}: {df.shape[0]} samples, {df.shape[1]} genera")
        transfer[kingdom], signatures[kingdom], probabilities[kingdom] = markers(df)
        print(transfer[kingdom].round(3).to_string(index=False))
        print(signatures[kingdom].head(15).round(4).to_string())

    with pd.ExcelWriter("markers.xlsx") as writer:
        for kingdom in KINGDOMS:
            transfer[kingdom].to_excel(
                writer, sheet_name=f"{kingdom} transfer", index=False
            )
            signatures[kingdom].to_excel(writer, sheet_name=f"{kingdom} signature")

    plot_habitat_transfer(probabilities, transfer)
    plot_habitat_signature(signatures)


if __name__ == "__main__":
    main()
