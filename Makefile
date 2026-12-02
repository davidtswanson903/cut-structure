# The deposit's targets. Every target runs from this directory with nothing outside it.
#   make check        the generated numbers current, and every computation reached its second way
#   make generate     every generated file: numbers, tables and figures
#   make numbers      write paper/numbers.tex, every number the paper prints, from compute/
#   make tables       write tables/ from compute/
#   make figures      draw figures/ from compute/
#   make conformance  each computed value against its record in records/, the deviation in standard errors
#   make runs         remake the stored heavy runs (the enstrophy budget at 96^3 and 128^3, and the deterministic
#                     map's replicas over independent seeds, one thread each, in parallel; minutes); make check
#                     reads them and never makes one
#   make paper        build the manuscript into paper/build/, with the journal's class beside paper/main.tex (its
#                     licence keeps it out of this deposit: Springer Nature's journal article LaTeX template package)
#   make lean-deps    fetch Mathlib's compiled files into lean/.lake (once, on a fresh checkout)
#   make lean         build the Lean proofs
# The interpreter: PYTHON if given, else this directory's .venv, else python on the path.
VENV_PYTHON := $(firstword $(wildcard $(CURDIR)/.venv/bin/python $(CURDIR)/.venv/Scripts/python.exe))
PYTHON ?= $(or $(VENV_PYTHON),python)
export PYTHONPATH := .

.PHONY: check generate numbers tables figures conformance runs paper lean-deps lean install

install:
	$(PYTHON) -m pip install -e ".[dev]"

check:
	$(PYTHON) -m compute.numbers --check
	$(PYTHON) -m compute.routes

generate: numbers tables figures

numbers:
	$(PYTHON) -m compute.numbers

tables:
	$(PYTHON) -m compute.tables

figures:
	$(PYTHON) -m compute.figures

conformance:
	$(PYTHON) -m compute.conformance

runs:
	OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 $(PYTHON) -m compute.enstrophy run 96 & \
	OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 $(PYTHON) -m compute.enstrophy run 128 & \
	OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 $(PYTHON) -m compute.quantized_steps replicas & \
	wait

paper: numbers
	@test -f paper/sn-jnl.cls -a -f paper/sn-mathphys-num.bst || (echo "make paper: put sn-jnl.cls and sn-mathphys-num.bst beside paper/main.tex, from Springer Nature's journal article LaTeX template package, version 3.1 (December 2024), at https://www.springernature.com/gp/authors/campaigns/latex-author-support"; exit 2)
	cd paper && pdflatex -interaction=nonstopmode -halt-on-error -output-directory=build main.tex && cd build && BIBINPUTS=.. BSTINPUTS=.. bibtex main && cd .. && pdflatex -interaction=nonstopmode -halt-on-error -output-directory=build main.tex && pdflatex -interaction=nonstopmode -halt-on-error -output-directory=build main.tex

lean-deps:
	cd lean && lake exe cache get

lean:
	cd lean && lake build
