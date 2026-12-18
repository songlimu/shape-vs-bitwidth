# Code and data bundle — "Bit width dominates shape in small language models"

Companion to the manuscript submitted to *Electronics* (MDPI). All numbers in the paper are
reproducible from `data/eval_summary_all.json` (1,116 records: row layout 696 + flat layout 420).

## Contents

- `code/` — training, quantisation and evaluation scripts actually run (snapshot of `本机src/`):
  `train.py`, `en_run.py`, `model.py`, `config.py`, `en_shapes.py`, `quantize.py`, `eval_en.py`,
  `run_grid.py`, `run_calibration.py`, `run_lr_sweep.py`, `subword_prepare.py`, `subword_run.py`,
  `fixed_steps_2000.py`, `residual_control.py`, `init_ablation_3m.py`, data preparation scripts
  (`prepare_fineweb_bytes.py`, `prepare_fineweb_bytes_ms.py`, …).
  Training recipe: batch 16 × 512 bytes (8,192 bytes/step), AdamW (β = 0.9/0.95), weight decay 0.1,
  grad clip 1.0, 2% linear warmup, cosine to 0.1×, lr = m_t · 6e-4·√(512/d), m_t = 1.0 / 0.5 / 0.125.
  Quantisation: RTN, symmetric, group 128, row layout (groups along the input dimension within each
  output row), uniform bit width for body and embedding, 8/4/3/2 bits.
- `analysis/` — `run_analysis.py` (pre-specified estimators E_S, E_B, R; ladder bootstrap),
  `make_figures.py`, `make_figures_v2.py`, `selection_report.txt`, `analysis_results.json`,
  plus the paper-building scripts (`merge_fulltext.py`, `build_fulltext_docx.py`,
  `make_appendix_md.py`, `build_appendix.py`).
- `data/` — `eval_summary_all.json` (all 1,116 evaluation records incl. 2000 per-window losses),
  `eval_holdout_all.json` (180 holdout records, seed 20261231), `附录A_逐run结果.csv` (flat table).
- `附录A_逐run结果.csv` — the per-run table (tier, shape, budget, seed, layout, bits, val_loss,
  ppl, size_mb, fp16, params, …).

## Reproduce

```
python analysis/run_analysis.py            # E_S / E_B / R tables, ladder re-sampling, holdout, subword, controls
python analysis/make_figures_v2.py         # Figures 1–4 (300 dpi) from data/eval_summary_all.json
```
(Renaming: the scripts read `eval_summary_all.json` from the folder of the original material pack;
point the `PACK` / `HERE` constants to `data/`.)

## Not included

Trained checkpoints (≈ 40 MB × 174) and the binary FineWeb-Edu corpus (20 B bytes) were not retained;
the run summaries (`runs_en/*/summary.json`, `metrics.jsonl`, configs) and all evaluation JSON files
are available in the accompanying material pack. Per-run evaluation records, JSON files and the
scripts above are available in this bundle.
