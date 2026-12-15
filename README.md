# Operating Characteristics of Pointwise Versus Global Visual Field Improvement Endpoints in Small-Sample Early-Phase Glaucoma Trials


[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25179162.svg)](https://doi.org/10.5281/zenodo.25179162)

**Author:** thule (Independent Research Project) | **Contact:** [GitHub Issues](https://github.com/thulejung-creator/er100-vf-endpoints/issues)  
**Date:** December 2026  
**Format:** Open Methodological Technical Report & Reproducible Simulation Suite (GitHub Release)

> **Scope & Disclaimer:** All simulated error rates reported here represent *operating characteristics under the specified pure-SITA Standard measurement-noise model* and are **not** clinical inferences regarding the efficacy or safety of ER-100 (`NCT07290244`) or any other investigational therapy.

---

## Read the Full Report

- **Read Full Text Online (Markdown):** [`paper/ER100_Methodological_Report.md`](paper/ER100_Methodological_Report.md)
- **PDF (GitHub Inline Reader):** [`paper/ER100_Methodological_Report.pdf`](paper/ER100_Methodological_Report.pdf)
- **Word Document:** [`paper/ER100_Methodological_Report.docx`](paper/ER100_Methodological_Report.docx)
- **Summary Tables:** [`tables/Table1_Case_and_Calibration.md`](tables/Table1_Case_and_Calibration.md) | [`tables/Table2_Reporting_Checklist.md`](tables/Table2_Reporting_Checklist.md)

---

## Key Findings at a Glance

1. **Severity-Dependent False-Positive Divergence:** Under the fixed rule of `>=15/52` Humphrey 24-2 locations improving strictly `>4 dB`, null crossings are absent in mild glaucoma (Artes 2014: `0/28` eyes; simulated `0.22%`) but frequent in moderate-to-advanced eyes (`MD -20 to -6 dB`: Indiana PWG `3/10 = 30.0%` [56–112 d], UWHVF routine care `73/221 = 33.0%`, pure-SITA reference simulation `23.71%` per eye / `14.20%` for a `>=2/3` cohort; rising to `21.83%` and `32.70%` under `+0.5` and `+1.0 dB` learning/expectancy drift).
2. **Confirmation Visits Beat Dual Baselines 3-to-1:** Requiring confirmation at both Day 56 and Day 112 cut 2-of-3 cohort FPR by **10.78 percentage points** (`14.20% -> 3.42%`), compared with **3.57 percentage points** (`14.20% -> 10.63%`) from duplicating baseline fields alone (combined: `1.73%`). This remained robust under positive cross-visit temporal autocorrelation (`rho_visit = 0.30`: `4.54%` single baseline, `2.57%` dual baseline).
3. **Complete Endpoint Rank Reversal at Matched 5% Cohort Alpha:**
   - **Diffuse Recovery (`+2.5 dB`):** 52-location unweighted mean achieved the highest power (`57.47%` vs. `45.88%` fixed pointwise; eccentricity-weighted central MD proxy: `59.73%`).
   - **Focal Recovery (10–15 contiguous damaged locations, `+6 dB`):** Damage-calibrated pointwise counts (adapted from De Moraes et al., 2026) achieved **`53.73%`** power, outperforming unweighted mean (`29.18%`) by **`+24.55 pp`** and the central-weighted MD proxy (`34.62%`) by **`+19.11 pp`**.

---

## Figures

### Figure 1: Empirical Positive Tail & Factorial False-Positive Decomposition
![Figure 1](figures/Figure1_Severity_and_Factorial_FPR.png)

### Figure 2: Equal-5%-Alpha Power Reversal (Diffuse vs. Focal Recovery)
![Figure 2](figures/Figure2_Equal_FPR_Power_Tradeoff.png)

### Figure 3: 52-Location Mathematical Counterexample & Quantization/Correlation Sensitivity
![Figure 3](figures/Figure3_Math_Boundary_and_Sensitivity.png)

---

## Repository Structure

```text
er100-vf-endpoints/
├── paper/
│   ├── ER100_Methodological_Report.md     # Full paper readable directly on GitHub
│   ├── ER100_Methodological_Report.pdf    # Main report (renders directly on GitHub)
│   └── ER100_Methodological_Report.docx   # Editable Word version
├── figures/                               # 300-dpi PNGs & vector PDFs (Figures 1–3)
├── tables/                                # Table 1 (calibration) & Table 2 (checklist)
├── code/
│   ├── R2_sita_factorial_sim.py           # Core 28,000-eye pure-SITA Monte Carlo simulator
│   ├── r5_sensitivity_sim.py              # Cross-visit autocorrelation & central-weighted MD checks
│   ├── R3_make_figures_and_tables.py      # Reproducible figure & table generation script
│   ├── build_templates.py                 # Indiana PWG spatial damage template extractor
│   ├── templates.npz                      # 70 deidentified Indiana PWG spatial templates
│   └── requirements.txt
├── results/                               # Audited benchmark & sensitivity CSV outputs
└── LICENSE
```

## Quick Reproduction

```bash
pip install -r code/requirements.txt
python code/R2_sita_factorial_sim.py
python code/r5_sensitivity_sim.py
```

## Archived Web References
- ClinicalTrials.gov (`NCT07290244`, updated May 19, 2026): [Live URL](https://clinicaltrials.gov/study/NCT07290244) | [Wayback Archive (Dec 10, 2026)](https://web.archive.org/web/20261210044301/https://clinicaltrials.gov/study/NCT07290244)
- Life Biosciences Phase 1 Interim Release (Oct 8, 2026): [Live URL](https://www.lifebiosciences.com/life-biosciences-announces-first-in-human-data-from-ongoing-phase-1-trial-evaluating-er-100-in-optic-neuropathies/) | [Wayback Archive (Dec 7, 2026)](https://web.archive.org/web/20261207075319/https://www.lifebiosciences.com/life-biosciences-announces-first-in-human-data-from-ongoing-phase-1-trial-evaluating-er-100-in-optic-neuropathies/)
