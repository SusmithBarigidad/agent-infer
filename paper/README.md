# Paper Artifact & Reproduction Guide

This directory contains the LaTeX source for our systems workshop / arXiv technical report:

> **Adaptive Cost-Aware Scheduling and In-Engine Step-Level TPOT Isolation for Mixed-SLO Agentic LLM Serving**

- [main.tex](main.tex) — Full two-column LaTeX source (IEEE/ACM-compatible style; verified against `references.bib` and raw JSON/CSV artifacts).
- [references.bib](references.bib) — Verified BibTeX citations.

## Reproducing Key Tables & Pareto Figures

Every table and figure reported in `main.tex` traces directly to committed experiment scripts and JSON/CSV outputs under `results/`:

1. **Pure-Rust Kernel & Engine Scaling (`EXP-12` vs `EXP-14`)**:
   ```bash
   python3 scripts/analyze_exp13_exp14.py
   ```
   Reads `results/runpod_a40_exp14/` and `results/runpod_a40/results/`.

2. **Gateway vs Internal Boundary (`EXP-16`)**:
   ```bash
   python3 scripts/analyze_exp16.py
   ```
   Reads `results/runpod_a40_exp16/`.

3. **12-Configuration Controlled A40 Evaluation & Pareto Curves (`EXP-17`)**:
   ```bash
   python3 scripts/analyze_exp17.py
   ```
   Generates CSVs and SVG plots in `results/runpod_a40_exp17/pareto/`.

4. **Equal-16k KV Pressure, `KV_TTL` Tagging & Multi-Model Validation (`EXP-18`)**:
   ```bash
   python3 scripts/analyze_exp18.py
   ```
   Generates CSVs and SVG plots in `results/runpod_a40_exp18/pareto/`.

## Compiling the LaTeX Paper

```bash
cd paper
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

Or with `latexmk`:

```bash
cd paper && latexmk -pdf main.tex
```
