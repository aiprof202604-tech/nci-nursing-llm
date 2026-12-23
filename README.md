# LLM response consistency on nursing clinical judgement — data, analysis code, and figures

This repository contains the data, analysis scripts, and figure-generation
code for the study:

> Tajima, H. (2026). When consistency stops tracking correctness: a
> predeployment evaluation of large language models on a national nursing
> licensing examination. *Applied Clinical Informatics*, 17, 1106–1114.
> https://doi.org/10.1055/a-3027-1697

The article was published on 23 December 2026 (manuscript
ACI-2026-07-RA-0313; earlier title: "...a deployment-safety evaluation of...").

**Revision (October 2026).** The analyses added in the revision — correlation by
unit of analysis, calibration with Brier decomposition, tie-corrected triage AUC
with a joint item bootstrap, the prompt audit and sensitivity analyses, and the
regeneration of the item pool from the official PDFs — are in
[`revision_r1/`](revision_r1/). The triage AUCs of the submitted version
(0.71 / 0.52 / 0.75) depended on an arbitrary order of tied items and are
superseded by the tie-corrected values (GPT-4o 0.77, Claude 0.50, Gemini 0.68).

The study comprises two experiments. In the current manuscript, **Study 2**
(the Japanese national examination) is the **primary** analysis and **Study 1**
(the English scenarios) is reported as **supplementary**. The repository layout
retains Study 1 at the top level for historical reasons.

- **Study 2 (primary)** — an independent, externally authored, cross-lingual
  external validation on 90 publicly released items of the Japanese National
  Nursing Examination
  (folder [`study2_japanese_national_exam/`](study2_japanese_national_exam/)).
- **Study 1 (supplementary)** — 30 author-written English nursing
  clinical-judgement scenarios
  (top-level `data/`, `scripts/`, `figures/`).

## Overview

We evaluated the response consistency of three commercial large language
models — **GPT-4o** (OpenAI), **Claude Opus 4.5** (Anthropic), and
**Gemini 2.5 Flash-Lite** (Google) — as a pre-deployment evaluation question:
what output consistency reveals, and fails to reveal, about correctness on
clinical-judgement items.

**Study 2 (primary)** re-runs the Study 1 design on 90 publicly released items
of the Japanese National Nursing Examination (厚生労働省 / MHLW; screened from
the 106th–115th examinations, 2017–2026; the 90 selected items come from the
107th–115th, 2018–2026): 990 cells (90 items × 11 model–temperature
conditions) × 30 trials = 29,700 analysed responses. See
[`study2_japanese_national_exam/README.md`](study2_japanese_national_exam/README.md).

**Study 1 (supplementary)** queried 30 nursing clinical scenarios spanning three
judgment categories (Knowledge, Ethical, Priority) 30 times at each of four
sampling temperatures (0.0, 0.5, 1.0, 1.5). The Claude × T = 1.5 cell was
rejected by the Anthropic API because Anthropic does not accept temperature
> 1.0, leaving 11 model–temperature conditions (9,900 attempted calls; 9,836
valid responses).

Response consistency is measured as
`C = 1 − H(R)/log₂(k)`, the normalised complement of the Shannon entropy
`H(R)` of the empirical response distribution over the repeated trials, where
`k` is the number of answer options for the item. A value of 1 indicates
perfect consistency; 0 indicates uniform random responding. Consistency is
reported jointly with accuracy. (In the source code and file names this
quantity is abbreviated `NCI`; it is a per-item measure, not a claim of a new
psychometric instrument.)

## Repository structure

```
nci-nursing-llm/
├── README.md                      # this file
├── LICENSE                        # MIT
├── CITATION.cff                   # citation metadata
├── requirements.txt               # Python dependencies
├── .gitignore
├── data/                          # Study 1 (English scenarios; supplementary)
│   ├── scenarios.csv              # 30 clinical scenarios (stem + 4 options)
│   ├── raw_responses.csv          # 10,800 cleaned API responses
│   ├── nci_summary.csv            # per-cell consistency (330 cells)
│   └── cell_summary.csv           # per (model × temp) summary (11 cells)
├── scripts/                       # Study 1 analysis
│   ├── run_experiment.py          # API runner (template; needs API keys)
│   ├── analyze.py                 # reproduces all reported statistics
│   └── make_figures.py            # generates the Study 1 figures
├── figures/                       # Study 1 figures
│   ├── Figure1_NCI_by_Temperature.{png,pdf}
│   ├── Figure2_NCI_by_Category.{png,pdf}
│   ├── Figure3_NCI_distribution.{png,pdf}
│   └── Figure4_NCI_vs_Accuracy.{png,pdf}
├── docs/
│   ├── data_dictionary.md         # column-by-column description
│   └── methodology.md             # study protocol summary
├── reanalysis_v31/                # canonical Study 2 reanalysis + headline-number checker
├── revision_r1/                   # code for the analyses added in the October 2026 revision
└── study2_japanese_national_exam/ # Study 2 (primary; cross-lingual validation)
    ├── README.md                  # Study 2 documentation
    ├── exp5_build_item_pool.py    # builds item pool from MHLW PDFs
    ├── exp5_select_items.py       # selects 90 items (30 per category)
    ├── exp5_run_full.py           # API runner (needs API keys)
    ├── exp5_analyze.py            # per-cell consistency/accuracy + summaries + figures
    ├── exp5_pool/exp5_prompts.csv # the 90 items used (stem, options, key, prompt)
    └── exp5_results/              # raw responses, per-cell metrics, summaries
```

## Quick start (Study 1)

### 1. Install dependencies

```bash
git clone https://github.com/aiprof202604-tech/nci-nursing-llm.git
cd nci-nursing-llm
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Reproduce the published statistics

```bash
python scripts/analyze.py
```

This reads `data/raw_responses.csv` and prints all values reported for
Study 1: per-cell mean consistency, Friedman χ² for temperature effects,
Kruskal–Wallis H for judgment-category effects, Fleiss' κ as the primary
convergent-validity measure, ICC(2,1) on a balanced 30 × 22 sub-sample as
a cross-reference, and per-model consistency–accuracy correlations.

### 3. Regenerate the figures

```bash
python scripts/make_figures.py
```

Outputs go to `figures/` (PNG at 600 dpi and PDF). All figures use a
colorblind-safe palette (Wong 2011).

### 4. Re-run the full experiment (optional, ~5–8 hours)

```bash
export OPENAI_API_KEY=...
export ANTHROPIC_API_KEY=...
export GEMINI_API_KEY=...
python scripts/run_experiment.py --workers 8
```

The `--dry-run` flag prints the call plan without making API requests.
For Study 2 (the primary analysis), see the instructions in
[`study2_japanese_national_exam/README.md`](study2_japanese_national_exam/README.md).

## Study 1 results (supplementary)

| Model | T = 0.0 | T = 0.5 | T = 1.0 | T = 1.5 |
|---|---|---|---|---|
| GPT-4o                | 0.985 (0.080) | 0.970 (0.101) | 0.950 (0.139) | 0.930 (0.176) |
| Claude Opus 4.5       | 1.000 (0.000) | 0.996 (0.019) | 0.984 (0.062) | — (API rejected) |
| Gemini 2.5 Flash-Lite | 1.000 (0.000) | 0.996 (0.019) | 0.991 (0.052) | 0.967 (0.076) |

Mean consistency (SD) per cell, n = 30 scenarios per cell.

- Temperature significantly degrades consistency for GPT-4o
  (Friedman χ²(3) = 13.36, p = .004) and Gemini (χ²(3) = 13.50, p = .004);
  not significant for Claude across the three feasible temperatures
  (χ²(2) = 3.71, p = .156).
- Judgment-category omnibus on scenario-level means is **not** significant
  (Kruskal–Wallis H(2) = 3.61, p = .16); descriptive ordering is
  Knowledge ≈ Priority > Ethical, driven by a small number of
  "reliably wrong" ethical scenarios in GPT-4o and Gemini.
- Consistency correlates very strongly with Fleiss' κ across the 11 cells
  (Pearson r = .996, Spearman ρ = .98), supporting convergent validity.
- Consistency–accuracy correlations are model-specific: Pearson r = .50
  (Spearman ρ = .82) for GPT-4o, r = .99 (ρ = 1.00) for Claude, and
  r = .07 (n.s.; ρ = .77) for Gemini; the near-zero Gemini Pearson value is
  produced by a few high-consistency/low-accuracy cells.

The primary analysis is Study 2, on the Japanese examination items; see
[`study2_japanese_national_exam/`](study2_japanese_national_exam/).
See `docs/methodology.md` for the full Study 1 protocol and
`data/scenarios.csv` for the 30 scenarios.

## Data integrity notes

- **Claude × T = 1.5 (900 rows):** all rejected by the Anthropic API
  with `400 invalid_request_error: temperature: range: 0..1`. These rows
  are retained in `raw_responses.csv` with `response = API_REJECTED_T_OUT_OF_RANGE`
  for transparency. They do **not** enter any consistency or statistical computation.
- **62 additional API rate-limit errors** (49 Claude, 12 Gemini, 1 GPT-4o)
  are marked `API_RATE_LIMITED`. Two Gemini responses had non-conforming
  format and are marked `INVALID_FORMAT`. (Corrected in October 2026; an
  earlier version of this note gave 13 Gemini and two GPT-4o.) The 9,836 valid responses
  represent 99.4% of the 9,900 attempted calls.
- All `request_id` values from the original raw error messages have been
  stripped to keep the public file free of vendor-specific telemetry.
- **Study 2 row counts:** the runner log
  (`study2_japanese_national_exam/exp5_results/raw.csv`, 30,909 rows) contains
  the 29,700 analysed responses plus 1,209 Claude requests that the API rejected
  before generation (HTTP 400, prepaid credit exhausted) and that were re-issued;
  de-duplication on `(item, model, temperature, trial)` keeping the last record
  removes them, and no combination has more than one successful response. See the
  Study 2 README for details.

## Citation

If you use this dataset or code, please cite the article and this repository.

```bibtex
@article{tajima2026consistency,
  title   = {When consistency stops tracking correctness: a pre-deployment
             evaluation of large language models on a national nursing
             licensing examination},
  author  = {Tajima, Hiroyuki},
  journal = {Applied Clinical Informatics},
  volume  = {17},
  pages   = {1106--1114},
  year    = {2026},
  doi     = {10.1055/a-3027-1697}
}
```

A `CITATION.cff` file is included for GitHub's "Cite this repository"
button, with the concept Zenodo DOI (10.5281/zenodo.19918930), which always
resolves to the latest version.

## Licence

- **Code** (`scripts/`, `study2_japanese_national_exam/*.py`): MIT Licence.
- **Data** (`data/`, `figures/`, `study2_japanese_national_exam/exp5_*`):
  Creative Commons Attribution 4.0 International (CC BY 4.0).

The 30 Study 1 scenarios were drafted with the assistance of an LLM
(Claude Opus 4.7, Anthropic) and reviewed by the author — distinct from the
three models evaluated. See `docs/methodology.md` for details.

## Contact

Hiroyuki Tajima · Faculty of Nursing, Shumei University · Japan
