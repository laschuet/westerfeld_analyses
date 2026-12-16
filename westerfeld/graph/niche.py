import pandas as pd
import numpy as np    
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import networkx as nx

from adjustText import adjust_text

from _utils import edge_kingdom_type
from ncm import taxa_bounds
from graph.comparison import _edge_color, _node_color, shared_edges

NICHE_BY_PREDICTION = {"above": "Generalist", "below": "Specialist", "neutral": None}


def ncm_niche_classification(results):
    """
    Generalists (above the NCM prediction) and specialists (below the NCM
    prediction) of one habitat, from the NCM results (see `ncm.ncm`) of all
    kingdoms in that habitat.

    Returns a DataFrame indexed by "Kingdom:Taxon" (the node names of the
    co-occurrence networks) with the columns `generalist_or_specialist`
    ("Generalist", "Specialist" or None for neutral taxa),
    `mean_relative_abundance` and `occurrence_frequency`.
    """
    bounds = pd.concat([taxa_bounds(result) for result in results], ignore_index=True)
    niche = pd.DataFrame(
        {
            "generalist_or_specialist": [
                NICHE_BY_PREDICTION[prediction] for prediction in bounds["Prediction"]
            ],
            "mean_relative_abundance": bounds["Mean Relative Abundance"].to_numpy(),
            "occurrence_frequency": bounds["Occurrence Frequency"].to_numpy(),
        },
        index=(bounds["Kingdom"].astype(str) + ":" + bounds["Taxa"].astype(str)).to_numpy(),
    )
    counts = niche["generalist_or_specialist"].fillna("Unclassified").value_counts()
    print(f"NCM niche classification ({results[0].label}): {counts.to_dict()}")
    return niche

# Niche of a taxon across the two habitat networks (see `niche_status`) and its
# ring style (colour, line width) in the network plots.
NICHE_STATUS_STYLE = {
    "Consistent Generalist": ("blue", 2.5),
    "Consistent Specialist": ("red", 2.5),
    "Niche Switched": ("orange", 3.0),
    "Other": ("#454545", 0.5),
}


def niche_status(G1, G2, node):
    """
    Niche of `node` in two habitat networks: "Consistent Generalist" or
    "Consistent Specialist" (same class in both), "Niche Switched" (generalist
    in one habitat, specialist in the other) or "Other" (unclassified in at
    least one habitat).
    """
    n1 = G1.nodes[node].get("generalist_or_specialist", "None")
    n2 = G2.nodes[node].get("generalist_or_specialist", "None")
    if n1 == n2 and n1 in ("Generalist", "Specialist"):
        return f"Consistent {n1}"
    if {n1, n2} == {"Generalist", "Specialist"}:
        return "Niche Switched"
    return "Other"


def _niche_legend_handles(counts):
    """Legend entries (with counts) for the classified niche statuses."""
    return [
        plt.Line2D(
            [0], [0], marker="o", color="w", markerfacecolor="gray", markersize=10,
            label=f"{status} (n={counts[status]})",
            markeredgecolor=color, markeredgewidth=width,
        )
        for status, (color, width) in NICHE_STATUS_STYLE.items()
        if status != "Other"
    ]

def _annotate_niche(G, df_lookup, niche):
    """
    Attach the lookup attributes plus the niche classification of the graph's
    habitat (see `ncm_niche_classification`) to each node. Node names and the
    index of `niche` are both "Kingdom:Taxon". Nodes without an NCM result are
    unclassified ("None") with NaN abundance and frequency.
    """
    nodes_attr = {}
    for node in G.nodes:
        if node in niche.index:
            spec_or_gen, mean_ab, occ_freq = niche.loc[node, [
                "generalist_or_specialist",
                "mean_relative_abundance",
                "occurrence_frequency",
            ]]
        else:
            print(f"Node '{node}' has no NCM result")
            spec_or_gen, mean_ab, occ_freq = None, np.nan, np.nan

        attributes = df_lookup.loc[node].copy()
        attributes["generalist_or_specialist"] = (
            spec_or_gen if spec_or_gen is not None else "None"
        )
        attributes["mean_relative_abundance"] = mean_ab
        attributes["occurrence_frequency"] = occ_freq

        nodes_attr[node] = attributes

    nx.set_node_attributes(G, nodes_attr)

def extract_niche_data(graphs, labels):
    """
    Extracts niche data from graphs and returns it as a structured DataFrame.
    """
    data = []
    
    for G, label in zip(graphs, labels):
        for node, attrs in G.nodes(data=True):
            mean_ab = attrs.get("mean_relative_abundance", np.nan)
            occ_freq = attrs.get("occurrence_frequency", np.nan)
            niche_class = attrs.get("generalist_or_specialist", "None")
            kingdom = attrs.get("kingdom", "Unknown")

            if not np.isnan(mean_ab) and not np.isnan(occ_freq) and mean_ab > 0:
                data.append({
                    "Habitat": label,
                    "Taxon": node,
                    "Kingdom": kingdom,
                    "Niche_Class": niche_class,
                    "Occurrence_Frequency": occ_freq,
                    "Mean_Relative_Abundance": mean_ab,
                    "Log_Mean_Abundance": np.log10(mean_ab),
                })

    df = pd.DataFrame(data)
    # DEBUG: Prüfe, ob Daten vorhanden sind
    if df.empty:
        print("⚠️ WARNUNG: extract_niche_data gab ein leeres DataFrame zurück!")
        print(f"  Anzahl der Graphen: {len(graphs)}")
        print(f"  Anzahl der Labels: {len(labels)}")
        print(f"  Anzahl der Nodes in allen Graphen: {sum(len(G.nodes) for G in graphs)}")
        print(f"  Anzahl der Nodes mit gültigen Daten: {len(data)}")
        print(f"  Spalten: {list(df.columns) if not df.empty else 'keine'}")
    
    return df

def plot_occurrence_vs_abundance_grid(
    graphs,
    labels,
    path="FigS2_occurrence_vs_abundance.png",
    figsize=(14, 7),
):
    """
    Plots Occurrence Frequency vs. Mean Relative Abundance for each habitat.
    """
    df = extract_niche_data(graphs, labels)

    fig, axes = plt.subplots(1, len(graphs), figsize=figsize)
    if len(graphs) == 1:
        axes = [axes]

    color_map = {
        "Generalist": "#2422b8",
        "Specialist": "#d62728",
        "None": "#7f7f7f",
    }
    
    marker_map = {
        "Fungi": "o",
        "Bacteria": "^"
    }

    unique_kingdoms = df["Kingdom"].unique()

    niche_values = df["Niche_Class"].dropna()
    unique_classes = set()
    for val in niche_values:
        unique_classes.add(str(val) if val is not None else "None")

    for ax, label in zip(axes, labels):
        df_habitat = df[df["Habitat"] == label]
        
        for kingdom in unique_kingdoms:
            for niche_class in unique_classes:
                # ✅ Konvertiere niche_class zu String
                niche_class_str = str(niche_class) if niche_class is not None else "None"
                
                subset = df_habitat[
                    (df_habitat["Kingdom"] == kingdom) & 
                    (df_habitat["Niche_Class"].astype(str) == niche_class_str)
                ]
                
                if not subset.empty:
                    ax.scatter(
                        subset["Log_Mean_Abundance"],
                        subset["Occurrence_Frequency"],  # ← Geändert von Niche_Breadth
                        c=color_map.get(niche_class_str, "#7f7f7f"),
                        marker=marker_map[kingdom],
                        label=f"{kingdom} {niche_class_str}" if ax == axes[0] else "",
                        alpha=0.7,
                        edgecolors='black',
                        linewidth=0.5,
                        s=50
                    )

        ax.set_xlabel("Log10(Mean Relative Abundance)")
        ax.set_ylabel("Occurrence Frequency")  # ← Geändert von Niche Breadth
        ax.set_title(label)
        ax.grid(True, linestyle='--', alpha=0.5)

    # Legenden erstellen
    handles, labels_legend = axes[0].get_legend_handles_labels()
    
    legend_marker = []
    for kingdom in unique_kingdoms:
        mk = marker_map.get(kingdom, "o")
        legend_marker.append(
            Line2D([0], [0], marker=mk, color="w", markerfacecolor="gray", 
                    markersize=10, label=kingdom, markeredgecolor='black')
        )
    
    legend_color = []
    for n_class in unique_classes:
        # None-Objekt zu String konvertieren für sicheren Vergleich
        n_class_str = str(n_class) if n_class is not None else "None"
        col = color_map.get(n_class_str, "gray")
        label_text = "Unclassified" if n_class_str == "None" else n_class_str
        legend_color.append(
            Line2D([0], [0], marker="o", color="w", markerfacecolor=col, 
                    markersize=10, label=label_text)
        )

    fig.legend(handles=legend_marker, loc="upper center", bbox_to_anchor=(0.5, 1.05), ncol=2, frameon=False, title="Kingdom")
    fig.legend(handles=legend_color, loc="upper center", bbox_to_anchor=(0.5, 1.12), ncol=3, frameon=False, title="Classification")

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close()
    return path