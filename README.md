# Code and data bundle — "Comparing Weight Bit Width and Depth-Width Shape in Small Language Models: A Controlled Study from 1M to 10M Parameters"

Companion to the manuscript submitted to *Applied Sciences* (MDPI); this is the
code-and-data bundle cited in the Data Availability Statement. An earlier version
of the manuscript was submitted to *Electronics* (MDPI; Manuscript ID:
electronics-4823673) on 19 December 2026 and returned by its editorial office
without external review; the data, figures, conclusions and this bundle are
unchanged. The previous title was "Bit width dominates shape in small language
models on a pre-specified dispersion metric" (v1.0).

Repository: https://github.com/songlimu/shape-vs-bitwidth ·
Zenodo DOI: https://doi.org/10.5281/zenodo.25383839

## Contents

- `code/` — training, quantisation and evaluation scripts used in the study:
  `train.py`, `en_run.py`, `model.py`, `config.py`, `en_shapes.py`, `quantize.py`,
  `eval_en.py`, `run_grid.py`, `run_calibration.py`, `run_lr_sweep.py`,
  `subword_prepare.py`, `subword_run.py`, `fixed_steps_2000.py`,
  `residual_control.py`, `init_ablation_3m.py`, data-preparation scripts
  (`prepare_fineweb_bytes.py`, `prepare_fineweb_bytes_ms.py`, …), and the
  remaining helper/analysis scripts kept from the experimental runs.
  Training recipe: batch 16 × 512 bytes (8,192 bytes/step), AdamW (β = 0.9/0.95),
  weight decay 0.1, grad clip 1.0, 2% linear warmup, cosine to 0.1×,
  lr = m_t · 6e-4·√(512/d), m_t = 1.0 / 0.5 / 0.125.
  Quantisation: RTN, symmetric, group 128, row layout (groups along the input
  dimension within each output row), uniform bit width for body and embedding,
  8/4/3/2 bits.
  The orchestration helpers (`wait_main_grid.py`, `wait_judge_lr2000.py`,
  `wait_judge_lr2000_v2.py`, `adaptive_lr2000.py`) expect a `runs_en/` folder
  at the bundle root, write logs under `logs/`, and start child processes with
  the current Python interpreter; the trained checkpoints themselves are not
  included.
- `analysis/` — `run_analysis.py` (pre-specified estimators E_S, E_B, R;
  matched three-shape ladder; two-level bootstrap), `make_figures_v2.py`
  (main Figures 1–3 and Figure A1 at 600 dpi), `seed1237_check.py`
  (reproduces Table A14), and the saved outputs `analysis_results.json`,
  `analysis_report.txt`, `selection_report.txt`, `selection_b2000.json`.
- `data/` —
  - `eval_summary_all.json` — all 1,116 evaluation records of the pre-specified
    three-seed sample (row layout 696, flat layout 420), including the 2,000
    per-window losses of each record.
  - `eval_holdout_all.json` — 180 holdout-window records (budget 2000, row
    layout, seeds 1234–1236, evaluation seed 20261231).
  - `eval_seed1237_all.json` — 36 evaluation records of the additional
    fourth-seed check (seed 1237; 1M ladder shapes `e1_d11`, `e1_d32`, `e1_d53`
    at 80, 320 and 2000 bytes/parameter).
  - `AppendixA_per_run_records.csv` — per-run table of the 1,116 main records
    (same content as the Supplementary Material file of the same name;
    20 columns: tier, shape, budget_bytes_per_param, seed, layout, body_bits,
    embed_bits, group_size, lr_mult, val_loss, val_ppl, size_mb, fp16_val_loss,
    delta_vs_fp16, params, n_layers, d_model, ffn_dim, d_over_L, mlp_ratio).
  - `AppendixA_seed1237_records.csv` — per-run table of the 36 seed-1237
    records (same 20 columns; same content as the Supplementary Material file).
  - `run_summaries.json` — one entry per completed training run (keyed by run
    directory name; model config, parameter count, steps, tokens, elapsed time).

## Reproduce

From the bundle root:

```
python analysis/run_analysis.py      # E_S / E_B / R tables, bootstrap, holdout, controls
python analysis/seed1237_check.py    # Table A14 (three-seed vs four-seed check)
python analysis/make_figures_v2.py   # Figures 1–3 and Figure A1 (600 dpi) -> figures/
```

All paths are relative to the bundle root. `run_analysis.py` writes
`analysis/analysis_results.json`. Its auxiliary sections 7 and 8 need the raw
backup folders `analysis/old` and `analysis/new`, which are not part of the
public bundle; they are skipped when those folders are absent. The figure
files written by `make_figures_v2.py` are `fig1_R_vs_scale.png` (Figure 1),
`fig2_effects_vs_budget.png` (Figure 2), `fig4_pareto_frontier.png`
(Figure 3) and `fig3_shape_ranking_2000.png` (Figure A1).

The 1,116-record sample is the pre-specified main sample (seeds 1234–1236).
The seed-1237 records are an additional noise check on the 1M ladder only;
they do not enter the main tables.

## Estimators

E_S = standard deviation (ddof=1) of the per-shape seed-mean 8-bit row-layout
validation loss; E_B = mean over seeds of the mean 8→4-bit validation-loss
increase across the ladder shapes; R = E_S / E_B. Re-sampling intervals use a
two-level bootstrap (4,000 replicates, seed 20261212). The definitions follow
the pre-specified analysis plan of 12 December 2026.

## Not included

Trained checkpoints, the binary FineWeb-Edu corpus and the per-step training
logs (`metrics.jsonl`) were not retained/archived because of their size. The
final per-run training summaries are provided in `data/run_summaries.json`;
all evaluation outputs used in the paper are in `data/`.
