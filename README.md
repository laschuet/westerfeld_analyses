# Westerfeld analyses

Analysis scripts for the fungal and bacterial communities in field soil and
rhizosphere of the long-term field experiment Westerfeld (Bernburg, Germany).

## Setup

1. Clone the repository:
   ```
   git clone https://github.com/laschuet/westerfeld_analyses.git
   ```
2. Install Python 3.12 and the dependencies with
   [uv](https://docs.astral.sh/uv):
   ```
   uv sync
   ```
3. Install LaTeX with the `cm-super` fonts (e.g., MacTeX or TeX Live), which
   typesets the text of the figures.
4. Download the [dataset](https://doi.org/10.20387/bonares-w669-gdsd) from the
   BonaRes Repository and put its CSV files into the directory that contains
   this repository, i.e., next to the repository folder.

## Analyses

Run the scripts from the root of this repository, e.g.:
```
uv run westerfeld/ncm.py
```
The results are written to the current directory.

| Script | Analysis | Results |
|---|---|---|
| `ordination.py` | t-SNE, PCoA, PERMANOVA, PERMDISP | `Fig1_*`, `FigS1_*`, `FigS2_*`, `ordination_*` |
| `ncm.py` | Neutral community model | `Fig2_*`, `Fig3_*`, `ncm_*` |
| `cooccurrence.py` | Co-occurrence networks | `FigS3_*`, `FigS4_*`, `cooccurrence*`, `common_edges.xlsx` |
| `markers.py` | Habitat classification and marker genera | `FigML1_*`, `FigML2_*`, `markers.xlsx` |
| `coupling.py` | Coupling of the rhizosphere to the field soil | `FigML3_*`, `coupling.xlsx` |

`ordination.py`, `ncm.py`, and `cooccurrence.py` also validate their results in
other crops and years (`*_validation.*`). The figures of the paper are written
as PDF and its tables as LaTeX (`*.tex`). Settings shared by all analyses are in
`westerfeld/_settings.py`.

## License

This work is licensed under the [MIT License](./LICENSE.txt).
