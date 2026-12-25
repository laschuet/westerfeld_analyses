import string
from itertools import groupby

import networkx as nx
import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr

# Characters with a special meaning in LaTeX text that table cells and figure
# labels may contain
LATEX_SPECIAL = str.maketrans({"_": r"\_", "&": r"\&", "%": r"\%", "#": r"\#"})


def latex_heading(columns):
    """
    Heading of a LaTeX table. Adjacent columns named "group|name" share the
    heading "group" above their names; all other headings span both lines.
    """
    parts = [tex(column).split("|") for column in columns]
    if all(len(part) == 1 for part in parts):
        return [" & ".join(part[0] for part in parts) + r" \\"]

    top, rules, bottom = [], [], []
    for (group, is_single), members in groupby(parts, lambda p: (p[0], len(p) == 1)):
        names = [member[-1] for member in members]
        if is_single:
            top.append(rf"\multirow{{2}}{{*}}{{{group}}}")
            bottom.append("")
            continue
        first = len(bottom) + 1
        top.append(rf"\multicolumn{{{len(names)}}}{{c}}{{{group}}}")
        rules.append(rf"\cmidrule(lr){{{first}-{first + len(names) - 1}}}")
        bottom += names
    return [" & ".join(top) + r" \\", "".join(rules), " & ".join(bottom) + r" \\"]


def latex_table(blocks, formats):
    blocks = [block for block in blocks if len(block)]
    columns = list(blocks[0].columns)
    alignment = "".join("r" if column in formats else "l" for column in columns)

    def row(cells):
        return " & ".join(cells) + r" \\"

    def cell(column, value):
        if column in formats:
            return formats[column].format(value)
        return genus_name(value) if column == "Genus" else tex(value)

    lines = [
        rf"\begin{{tabular}}{{{alignment}}}",
        r"\toprule",
        *latex_heading(columns),
        r"\midrule",
    ]
    for index, block in enumerate(blocks):
        if index:
            lines.append(r"\midrule")
        for record in block.to_dict("records"):
            lines.append(row(cell(column, record[column]) for column in columns))
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def tex(text):
    return str(text).translate(LATEX_SPECIAL)


def genus_name(genus):
    # Placeholders such as "Devosiaceae_gen" are not genus names and stay upright
    is_placeholder = "_gen" in genus or "aceae_" in genus
    return tex(genus) if is_placeholder else rf"\textit{{{tex(genus)}}}"


def panel_labels(axes, names):
    for letter, ax, name in zip(string.ascii_lowercase, np.ravel(axes), names):
        ax.set_title(rf"\textbf{{{letter}}}\enspace {name}", loc="left")


def write_latex_tables(tables):
    for label, table in tables.items():
        with open(f"{label}.tex", "w") as file:
            file.write(table)


def calc_iou(d1, d2):
    """Jaccard index (intersection over union) of two collections."""
    union = set(d1 + d2)
    intersect = np.intersect1d(d1, d2)
    return len(intersect) / len(union)


def _parse_node_kingdom(G: nx.Graph, node):
    if "kingdom" in G.nodes[node]:
        return G.nodes[node]["kingdom"]
    if isinstance(node, str) and ":" in node:
        return node.split(":", 1)[0]
    return None


def _canonical_edge_kingdom_type(kingdom_a, kingdom_b):
    if kingdom_a is None or kingdom_b is None:
        return None
    if kingdom_a == kingdom_b:
        return f"{kingdom_a}-{kingdom_a}"
    if {kingdom_a, kingdom_b} == {"Fungi", "Bacteria"}:
        return "Fungi-Bacteria"
    return "-".join(sorted([kingdom_a, kingdom_b]))


def edge_kingdom_type(G: nx.Graph, u, v):
    attr = G.edges[u, v].get("kingdom_edge")
    if attr is not None:
        return attr
    return _canonical_edge_kingdom_type(
        _parse_node_kingdom(G, u), _parse_node_kingdom(G, v)
    )


def _annotate_kingdoms(G):
    nx.set_node_attributes(
        G,
        {node: _parse_node_kingdom(G, node) for node in G.nodes},
        "kingdom",
    )
    nx.set_edge_attributes(
        G,
        {(u, v): edge_kingdom_type(G, u, v) for u, v in G.edges},
        "kingdom_edge",
    )


def center(df, key, train):
    """Subtract per-`key` means estimated on the rows in `train` (boolean)."""
    df = pd.DataFrame(df).reset_index(drop=True)
    means = df[train].groupby(key[train]).mean().reindex(key)
    if means.isna().any(axis=None):
        raise ValueError("Groups without training rows.")
    means = means.to_numpy()
    return df.to_numpy() - means, means


def tree_shap(model, X):
    """TreeSHAP values (samples x features) for classifiers of the positive class."""
    values = np.asarray(
        shap.TreeExplainer(model).shap_values(X, check_additivity=False)
    )
    return values[:, :, 1] if values.ndim == 3 else values


def shap_direction(X, values):
    """Sign of the Spearman correlation between each feature and its SHAP values."""
    return np.array(
        [np.sign(spearmanr(X[:, j], values[:, j])[0]) for j in range(X.shape[1])]
    )
