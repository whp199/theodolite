# Theodolite 60-Layer Gemma-4-31B-it Neuron Census — arXiv Preprint

This directory holds the LaTeX source, bibliography, build automation, and figures for the technical preprint:

> **Theodolite: A Complete 60-Layer Input- and Output-Side Neuron Census of Gemma-4-31B-it**  
> Eric Juul (Independent Researcher)

## Directory Layout

- `main.tex` — arXiv-ready LaTeX preprint (`article` class, single-column preprint layout, compatible with both arXiv `pdflatex + bibtex` and `tectonic`).
- `references.bib` — Verified BibTeX bibliography drawn from [`../REFERENCES.md`](../REFERENCES.md) and foundational mechanistic interpretability literature.
- `Makefile` — Reproducible PDF build (`make pdf`), log verification (`make check-log`), and clean arXiv source tarball packager (`make arxiv-bundle`).
- `figures/fig1..4_*.pdf` — Vector PDF figures generated directly from Theodolite's census and Levelling artifacts via `paper/scripts/make_paper_figures.py`.
- `data/calibration_checks.json` — Null pass rates, estimated false shares, audit splits and control tails, recomputed on the CPU from the Tier-1 Parquet release by `paper/scripts/calibration_checks.py`.
- `data/case_studies.json` — Verified cross-layer concept case studies queried directly from the Tier-1 Parquet release via `paper/scripts/query_case_studies.py`.

## Redrawing the Figures

```bash
python paper/scripts/calibration_checks.py    # first: figures 1-3 read its JSON
python paper/scripts/make_paper_figures.py
```

Both run on the CPU and read the Tier-1 Parquet files from `atlas_data/exports/hf_census/data`; set `THEODOLITE_HF_CENSUS_DIR` if they are elsewhere. The figures are drawn at print size (475 pt, the text width), so `main.tex` includes them unscaled.

## Building the PDF

### Standard TeX Live (`pdflatex` + `bibtex`, matches arXiv's build pipeline)

```bash
cd paper
make pdf ENGINE=pdflatex
make check-log
```

### User-Space `tectonic`

```bash
cd paper
make pdf ENGINE=tectonic
```

If vector figures live outside `paper/figures/`, pass `FIGURES_DIR=/path/to/figures`:

```bash
make pdf FIGURES_DIR=/path/to/figures
```

## Creating the arXiv Submission Tarball

```bash
cd paper
make -B pdf
make check-log
make arxiv-bundle
```

This creates `theodolite_census_arxiv.tar.gz` containing only `main.tex`, `references.bib`, `main.bbl`, and `figures/fig*.pdf` — excluding all `.aux`, `.log`, `.out`, `.blg`, `.toc`, raster PNGs, scripts, and JSON files.

## arXiv Submission Checklist

- **Categories:** `cs.LG` primary, `cs.CL` cross-list.
- **Endorsement:** a first submission to `cs.LG` needs a personal endorsement from an established arXiv author in the area. arXiv asks authors not to mail many possible endorsers at once.
- **Abstract field:** at most 1,920 characters, plain ASCII, no LaTeX commands. The abstract in `main.tex` is about 1,550 characters; paste it with the markup removed.
- **License:** arXiv perpetual non-exclusive license or CC BY 4.0 (code and datasets are Apache-2.0).
- **Generative AI:** arXiv expects its use to be reported in the paper, and the author answers for every claim. The Acknowledgments say what was done.
- **Bibliography:** arXiv does not run `bibtex` when only a `.bib` file is uploaded. Check that `main.bbl` is inside `theodolite_census_arxiv.tar.gz`.
- **Before submitting:**
  1. `make -B pdf && make check-log && make arxiv-bundle` (`-B` forces the build, which writes `main.bbl`). Rebuild the bundle after any edit; an older one holds the older text.
  2. Compile the bundle once with `pdflatex` or in arXiv's preview. The committed PDF was built with `tectonic`.
  3. Compare the numbers with `docs/CENSUS_REPORT.md`, `docs/LEVELLING_SHOWCASE.md` and the two JSON files in `paper/data/`.
  4. Open the four public links: code, explorer, Tier-1 dataset, Tier-2 archive.
  5. Look at every rendered page, including the 60-layer tables in Appendix A.
