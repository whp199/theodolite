# Reproducible build and arXiv source packaging for Theodolite's 60-layer census preprint.
# Supports both standard arXiv pdflatex+bibtex and user-space tectonic.

MAIN         := main
TARGET_PDF   := theodolite_census.pdf
ARXIV_BUNDLE := theodolite_census_arxiv.tar.gz
FIGURES_DIR  ?= figures

# Auto-detect compiler unless overridden (ENGINE=pdflatex | tectonic)
ENGINE ?= $(shell if command -v pdflatex >/dev/null 2>&1; then echo pdflatex; elif command -v tectonic >/dev/null 2>&1; then echo tectonic; else echo missing; fi)
TECTONIC_FLAGS ?=

TEXINPUTS_VAL := .:$(FIGURES_DIR):

.PHONY: all pdf arxiv-bundle check-log clean distclean help

all: pdf

pdf: $(TARGET_PDF)

$(TARGET_PDF): $(MAIN).tex references.bib
ifeq ($(ENGINE),pdflatex)
	TEXINPUTS="$(TEXINPUTS_VAL)" pdflatex -interaction=nonstopmode -halt-on-error $(MAIN).tex
	bibtex $(MAIN)
	TEXINPUTS="$(TEXINPUTS_VAL)" pdflatex -interaction=nonstopmode -halt-on-error $(MAIN).tex
	TEXINPUTS="$(TEXINPUTS_VAL)" pdflatex -interaction=nonstopmode -halt-on-error $(MAIN).tex
	cp -f $(MAIN).pdf $(TARGET_PDF)
else ifeq ($(ENGINE),tectonic)
	tectonic $(TECTONIC_FLAGS) -k --keep-logs -Z search-path="$(FIGURES_DIR)" $(MAIN).tex
	cp -f $(MAIN).pdf $(TARGET_PDF)
else
	$(error No LaTeX engine found. Install TeX Live (pdflatex + bibtex) or tectonic, or pass ENGINE=...)
endif

check-log:
	@if [ ! -f $(MAIN).log ]; then echo "No $(MAIN).log found; run 'make pdf' first."; exit 1; fi
	@echo "=== Checking $(MAIN).log for undefined refs/citations and severe overfull boxes ==="
	@! grep -E "LaTeX Warning: (Reference|Citation) .* undefined|There were undefined references|There were multiply-defined labels" $(MAIN).log
	@grep -E "Overfull \\\\hbox" $(MAIN).log || echo "Zero Overfull hbox warnings."

# Clean arXiv source bundle: main.tex, references.bib, main.bbl (if built), and vector PDF figures only.
# Excludes build junk (.aux, .log, .out, .blg, .fls, .fdb_latexmk, .toc, .synctex.gz), PNGs, and scripts.
arxiv-bundle:
	@[ -f $(MAIN).bbl ] || { echo "ERROR: no $(MAIN).bbl; run 'make -B pdf' first (arXiv does not run bibtex)."; exit 1; }
	@rm -rf .arxiv_stage $(ARXIV_BUNDLE)
	@mkdir -p .arxiv_stage/figures
	@cp $(MAIN).tex references.bib .arxiv_stage/
	@cp $(MAIN).bbl .arxiv_stage/
	@if ls $(FIGURES_DIR)/fig*.pdf >/dev/null 2>&1; then \
		cp $(FIGURES_DIR)/fig*.pdf .arxiv_stage/figures/; \
	else \
		echo "ERROR: Missing vector figure PDFs in $(FIGURES_DIR)/fig*.pdf"; \
		rm -rf .arxiv_stage; \
		exit 1; \
	fi
	@tar -czf $(ARXIV_BUNDLE) -C .arxiv_stage .
	@rm -rf .arxiv_stage
	@echo "Created $(ARXIV_BUNDLE):"
	@tar -tzf $(ARXIV_BUNDLE)

clean:
	rm -f $(MAIN).aux $(MAIN).bbl $(MAIN).blg $(MAIN).fdb_latexmk $(MAIN).fls \
	      $(MAIN).log $(MAIN).out $(MAIN).toc $(MAIN).synctex.gz $(MAIN).bcf $(MAIN).run.xml
	rm -rf .arxiv_stage

distclean: clean
	rm -f $(MAIN).pdf $(TARGET_PDF) $(ARXIV_BUNDLE)

help:
	@echo "Targets:"
	@echo "  make pdf                      Compile $(TARGET_PDF) (auto-detects pdflatex or tectonic)"
	@echo "  make pdf ENGINE=tectonic      Compile with tectonic"
	@echo "  make pdf FIGURES_DIR=/path    Compile using vector figures from an external directory"
	@echo "  make check-log                Verify zero undefined citations/refs in $(MAIN).log"
	@echo "  make arxiv-bundle             Build clean $(ARXIV_BUNDLE) for arXiv submission"
	@echo "  make clean / distclean        Remove auxiliary files (and compiled PDF / bundle)"
