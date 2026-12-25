SEED = 42

# Main data selection of the paper
YEARS = 2019
CROPS = ["Winter wheat 1", "Winter wheat 2"]
HABITATS = ["Field_Soil", "Rhizosphere"]
KINGDOMS = ["Fungi", "Bacteria"]
TAXONOMY = "Genus"

# Samples with a low share of reads in one phylum, per kingdom: (phylum,
# threshold). In 2019 winter wheat, the share of Actinomycetota reads splits the
# bacterial samples into two groups: about half have at most 4.3 % (median
# 1.5 %), the others at least 5.1 % (median 21 %). The low samples cluster in
# winter wheat 1 (suspected technical cause: extraction/PCR/sequencing batch).
LOW_PHYLUM = {"Bacteria": ("Actinomycetota", 0.05)}

# If True, `common_preparation` removes the samples flagged by LOW_PHYLUM, so
# every analysis works without them. Set to False to keep them.
EXCLUDE_LOW_PHYLUM = False

# Minimum number of reads per sample. Rarefaction removes samples with fewer reads
# before rarefying to the smallest remaining sample, so one very shallow sample
# does not set the depth for all others. In 2019 winter wheat, this affects
# only one bacterial sample (2,392 reads; next smallest 6,585), which is also a
# low-Actinomycetota sample. 0 disables the filter.
MIN_READS = 6000

# Taxa must be present in at least this share of the samples (co-occurrence
# networks and machine-learning analyses). The 50 % rule follows Mo et al.
# (2024, doi:10.1038/s42003-024-07059-8), who keep only ASVs present in at
# least half of the samples and cite Yuan et al. (2021,
# doi:10.1038/s41558-021-00989-9) for it.
MIN_PREVALENCE = 0.5

# Groups (year x crop [x beneficial], see `sample_groups`) with fewer samples
# per habitat are left out of the machine-learning analyses and validations
MIN_GROUP_SIZE = 8

# Settings for figures and tables. Colors are from the colorblind-safe palette
# of Okabe and Ito (https://jfly.uni-koeln.de/color/), one meaning per color.
# Fill, hatching, or marker always repeat what a color shows, as Communications
# Biology asks for.
HABITAT_COLORS = {"Field_Soil": "#E69F00", "Rhizosphere": "#009E73"}
HABITAT_FACES = HABITAT_COLORS | {"Rhizosphere": "white"}
HABITAT_HATCHES = {"Field_Soil": "", "Rhizosphere": "/////"}
KINGDOM_COLORS = {"Fungi": "#CC79A7", "Bacteria": "#0072B2"}
KINGDOM_MARKERS = {"Fungi": "o", "Bacteria": "s"}
# NCM prediction of a genus (see `ncm.predictions`)
PREDICTION_COLORS = {"below": "#D55E00", "neutral": "0.45", "above": "#56B4E9"}
PREDICTION_MARKERS = {"below": "v", "neutral": "o", "above": "^"}
HABITAT_LABELS = {"Field_Soil": "FS", "Rhizosphere": "RH"}
HABITAT_NAMES = {"Field_Soil": "Field soil", "Rhizosphere": "Rhizosphere"}
CROP_LABELS = {
    "Winter wheat 1": "WW1",
    "Winter wheat 2": "WW2",
    "Winter rapeseed": "WR",
    "Grain maize": "GM",
}
# Figures are drawn at their printed size: the text width of the journals in
# question (Springer: 174 mm; Elsevier and BMC: 170--190 mm)
FIGURE_WIDTH = 174 / 25.4
# Lettering in Helvetica (Communications Biology asks for 8 to 12 pt)
FIGURE_STYLE = {
    "text.usetex": True,
    "text.latex.preamble": r"\usepackage{sansmath}\sansmath",
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica"],
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.labelsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "legend.frameon": False,
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.minor.width": 0.4,
    "ytick.minor.width": 0.4,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "xtick.minor.size": 1.5,
    "ytick.minor.size": 1.5,
    "lines.linewidth": 1,
    "patch.linewidth": 0.6,
    "hatch.linewidth": 0.6,
    "boxplot.boxprops.linewidth": 0.6,
    "boxplot.whiskerprops.linewidth": 0.6,
    "boxplot.capprops.linewidth": 0.6,
    "boxplot.medianprops.linewidth": 0.8,
    "figure.constrained_layout.use": True,
    "savefig.dpi": 600,
}
