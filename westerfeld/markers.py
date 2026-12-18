import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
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
    HABITAT_COLORS,
    HABITAT_LABELS,
    KINGDOMS,
    MIN_GROUP_SIZE,
    MIN_PREVALENCE,
    SEED,
    TAXONOMY,
    YEARS,
)
from _utils import shap_direction, tree_shap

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
        marker), rank in each test group and whether the genus is in the top
        `top` and shifts in the same direction in every test group.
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
            "marker": np.where(direction > 0, "RH", "FS"),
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


def plot_habitat_transfer(probabilities, transfer, path="FigML1_habitat_transfer.png"):
    fig, axes = plt.subplots(
        1, len(probabilities), figsize=(7 * len(probabilities), 5), sharey=True
    )
    rng = np.random.default_rng(SEED)
    for ax, (kingdom, kingdom_probabilities) in zip(
        np.atleast_1d(axes), probabilities.items()
    ):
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
                    s=14,
                    color=HABITAT_COLORS[habitat],
                    alpha=0.8,
                    label=HABITAT_LABELS[habitat] if position == 0 else None,
                )
            auc = transfer[kingdom].set_index("group").loc[group, "auc"]
            if not np.isnan(auc):
                ax.text(position, 1.04, f"AUC {auc:.2f}", ha="center", fontsize=8)
        ax.axhline(0.5, color="grey", lw=0.8, ls="--")
        labels = groups
        for crop, short in CROP_LABELS.items():
            labels = [label.replace(crop, short) for label in labels]
        ax.set_xticks(
            range(len(groups)),
            [label.replace(" ", "\n") for label in labels],
            fontsize=8,
        )
        ax.set_ylim(-0.05, 1.1)
        trained_on = ", ".join(CROP_LABELS.get(crop, crop) for crop in CROPS)
        ax.set_title(f"{kingdom}: trained on {YEARS} {trained_on}", fontsize=10)
    np.atleast_1d(axes)[0].set_ylabel("Predicted probability of rhizosphere")
    np.atleast_1d(axes)[0].legend(loc="center left")
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def plot_habitat_signature(signatures, top=15, path="FigML2_habitat_signature.png"):
    fig, axes = plt.subplots(1, len(signatures), figsize=(6 * len(signatures), 6))
    for ax, (kingdom, signature) in zip(np.atleast_1d(axes), signatures.items()):
        signature = signature.head(top).iloc[::-1]
        colors = [
            HABITAT_COLORS["Rhizosphere" if marker == "RH" else "Field_Soil"]
            for marker in signature["marker"]
        ]
        ax.barh(range(len(signature)), signature["mean_abs_shap"], color=colors)
        conserved = (
            signature["top_in_all_groups"] & signature["same_shift_in_all_groups"]
        )
        labels = [
            f"{genus} *" if is_conserved else genus
            for genus, is_conserved in zip(signature.index, conserved)
        ]
        ax.set_yticks(range(len(signature)), labels, fontsize=8)
        ax.set_xlabel("mean |SHAP| (training samples)")
        ax.set_title(f"{kingdom}", fontsize=10)
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=color) for color in HABITAT_COLORS.values()
    ]
    np.atleast_1d(axes)[-1].legend(
        handles, ["higher in FS", "higher in RH"], loc="lower right"
    )
    fig.text(0.01, 0.01, "* top 20 and same direction in every test group", fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=300)
    plt.close(fig)


def main():
    print("-----------")
    print("| MARKERS |")
    print("-----------")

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
