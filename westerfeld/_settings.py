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

# Settings for figures and tables
HABITAT_COLORS = {"Field_Soil": "#FF8C00", "Rhizosphere": "#2E8B57"}
HABITAT_LABELS = {"Field_Soil": "FS", "Rhizosphere": "RH"}
CROP_LABELS = {
    "Winter wheat 1": "WW1",
    "Winter wheat 2": "WW2",
    "Winter rapeseed": "WR",
    "Grain maize": "GM",
}
