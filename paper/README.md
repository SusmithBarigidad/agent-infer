# Paper Artifact & EuroMLSys Submission Guide

This directory contains the ACM SIGPLAN (`acmart`, `sigplan,10pt`) LaTeX source prepared for submission to the **European Workshop on Machine Learning and Systems (EuroMLSys)** (co-located with EuroSys) and arXiv (`cs.DC` / `cs.LG` / `cs.PF`):

> **Adaptive Cost-Aware Scheduling and In-Engine Step-Level TPOT Isolation for Mixed-SLO Agentic LLM Serving**

- [main.tex](main.tex) — Two-column ACM SIGPLAN manuscript (`\documentclass[sigplan,10pt]{acmart}`), structured for the 6-page EuroMLSys technical limit (excluding bibliographic references) plus an optional post-bibliography reproducibility appendix on a new page.
- [references.bib](references.bib) — Verified BibTeX citations (`kwon2023pagedattention`, `zheng2024sglang`, `agrawal2024sarathi`, `lin2024parrot`, `juravsky2024hydragen`, `zheng2024batchllm`, `autellix2025`, `kvflow2025`, `continuum2025`, `topas2026`, `cachescout2026`, `jimenez2024swebench`).

---

## EuroMLSys Submission Guidelines & Schedule

Per the official guidelines at `https://euromlsys.eu/#submission`:
- **Format**: 8.5×11-inch PDF, **10-point two-column** layout using the official ACM SIGPLAN LaTeX template (`\documentclass[sigplan,10pt]{acmart}`).
- **Length**: Up to **6 pages** of technical content (including figures and tables); **bibliographic references do not count** toward the 6-page limit. An optional **appendix** (no page limit) may be included in the same PDF starting on a new page immediately after the bibliography.
- **Review Model**: **Single-blind** (`review`/`anonymous` options are *not* required; author names and affiliations appear on the submission).
- **Publication / Timing**:
  - **EuroMLSys '26** ran on a February submission schedule (paper deadline **Feb 15–24**, notification **Mar 17–22**, camera-ready **Apr 2–10**, workshop **Apr 27, 2026**).
  - For **EuroMLSys '27** (co-located with EuroSys '27 in Rabat, Morocco), watch `https://euromlsys.eu` and `https://2027.eurosys.org` for the winter CfP, which historically sets submissions in **early-to-mid February**.
  - Posting a preprint on **arXiv (`cs.DC`)** alongside the open-source repository prior to workshop submission is permitted under ACM policy, with camera-ready proceedings archived in the ACM Digital Library (opt-out available).

## Pre-Submission Checklist

1. Replace the placeholder `\author{...}` block in [main.tex](main.tex) with your full author names, affiliations, and emails.
2. Upload `paper/main.tex` and `paper/references.bib` to Overleaf (or compile locally with TeX Live + `acmart` installed) and confirm the main text ends at or before **Page 6** before `\bibliographystyle{ACM-Reference-Format}`.
3. Export CSVs/SVGs cleanly if reproducing figures from raw traces:
   ```bash
   python3 scripts/analyze_exp13_exp14.py
   python3 scripts/analyze_exp16.py
   python3 scripts/analyze_exp17.py
   python3 scripts/analyze_exp18.py
   python3 scripts/analyze_exp19.py
   ```

## Compiling Locally (TeX Live / Overleaf)

```bash
cd paper
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```
