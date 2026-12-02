# Paper Artifact, arXiv Bundle & EuroMLSys Submission Guide

This directory contains the ACM SIGPLAN (`acmart`, `sigplan,10pt,nonacm`) LaTeX source prepared for **arXiv (`cs.DC`)** and **EuroMLSys '27**:

> **Adaptive Cost-Aware Scheduling and In-Engine Step-Level TPOT Isolation for Mixed-SLO Agentic LLM Serving**

- [main.tex](main.tex) — Two-column ACM SIGPLAN manuscript (`\documentclass[sigplan,10pt,nonacm]{acmart}`), 6-page technical scope + bibliography + post-bib reproducibility appendix.
- [main.bbl](main.bbl) — Pre-compiled `ACM-Reference-Format` bibliography required by arXiv alongside `main.tex`.
- [references.bib](references.bib) — Verified BibTeX database (`12` entries).
- `arxiv_submission.tar.gz` — Ready-to-upload flat tar archive containing `main.tex` and `main.bbl` at archive root.

---

## Uploading to arXiv (`https://arxiv.org/submit`)

1. Sign in to **arXiv** (`https://arxiv.org/submit`), start a new submission, and choose:
   - **Primary Category**: `cs.DC` (Distributed, Parallel, and Cluster Computing)
   - **Cross-list Categories**: `cs.LG` (Machine Learning), `cs.PF` (Performance)
   - **License**: arXiv.org perpetual non-exclusive license (or CC-BY-4.0)
2. Upload **`paper/arxiv_submission.tar.gz`** *(contains flat `main.tex` + `main.bbl`, configured with `nonacm` to suppress ACM copyright boxes)*.
3. Click **Process Files** and visually verify the rendered PDF page count (main body fits within 6 pages before References, with Appendix on page 8+). *(Tip: you can also test-compile in Overleaf first using `main.tex` + `references.bib`.)*
4. Paste metadata:
   - **Title**: `Adaptive Cost-Aware Scheduling and In-Engine Step-Level TPOT Isolation for Mixed-SLO Agentic LLM Serving`
   - **Authors**: `Susmith Barigidad`
   - **Comments**: `6 pages main text + references and appendix. Open-source vLLM V1 plugin (vllm-acaas) & Rust runtime: https://github.com/SusmithBarigidad/agent-infer`

---

## EuroMLSys '27 Submission Checklist (`https://euromlsys.eu/#submission`)

- **Format**: 8.5×11-inch PDF, **10-point two-column** layout using ACM SIGPLAN (`\documentclass[sigplan,10pt]{acmart}` — drop `nonacm` or keep `\setcopyright{none}` per CfP).
- **Length**: Up to **6 pages** of technical content (including figures and tables); **bibliographic references excluded**; optional appendix starting on a new page immediately after bibliography.
- **Review Model**: **Single-blind**.
- **Schedule**: EuroMLSys '26 deadline was Feb 15–24 AoE (workshop Apr 27, 2026); watch `https://euromlsys.eu` and `https://2027.eurosys.org` for EuroMLSys '27 deadlines (historically **early-to-mid February**).

## Reproducing Paper Figures & Tables Locally

```bash
python3 scripts/analyze_exp13_exp14.py
python3 scripts/analyze_exp16.py
python3 scripts/analyze_exp17.py
python3 scripts/analyze_exp18.py
python3 scripts/analyze_exp19.py
```
