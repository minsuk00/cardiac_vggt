# training/splits/ — the single home for every split file

Format: `[train]` / `[val]` / `[test]` sections, one `<source_dir>/<subject>` rel path per line
under `data_root = scratch/data`, `#` comments. Read by `MRIDataset._find_subjects`.

| file | status | what |
|---|---|---|
| **`pooled_curated_v5.txt`** | **LIVE** (2026-12-23) | v4 minus the 32 train subjects whose CineMA-acdc GT segmentation is wrong (visual QC; list in `qc_exclude_cinema_train_v5.csv`), because their training phase label φ comes from that segmentation. Val and test identical to v4. **518/75/144.** Built by `tools/build_curated_split_v5.py`. |
| `qc_exclude_cinema_train_v5.csv` | record | The 32 train subjects removed in v5: `id, kind, cells` (phase:slice of the error), `note`. |
| `pooled_curated_v4.txt` | superseded for training (kept; `Pvol_cin_v4` was trained on it) | v3 minus the 106 subjects whose 12-frame GT cine does not close into one cardiac cycle (CineMA-acdc LV curve: \|f(t11) − f(t0)\| ≥ 0.6 — diastole truncated or systole missing; 99 are CMRxRecon2025), dropped from train, val and test because the multi-beat hrv/af simulation joins t11 → t0. **550/75/144.** Built by `tools/build_curated_split_v4.py` from `cycle_check_v3_cinema.csv` (`tools/cycle_check.py`). docs/149. |
| `qc_exclude_cycle_v4.csv` | record | The 106 subjects removed in v4: `id, section, kind, wrap, f_t0, f_t11, ed, es, img_far, img_jump`. |
| `cycle_check_v3_cinema.csv` | record | Per-subject CineMA LV curve (lv0..lv11) and the image-based closure metrics for all 875 v3 subjects; input of the v4 builder. |
| `pooled_curated_v3.txt` | superseded (kept; live 2026-12-15 → 12-23) | v2 minus the 23 val/test subjects whose GT cine CineMA-acdc cannot segment reliably (17 test + 6 val, list + reason in `qc_exclude_cinema_acdc.csv`). Dropped from every metric, PSNR included, so all numbers share one cohort; train unchanged. **628/84/163.** Built by `tools/build_curated_split_v3.py`. docs/147 §13b, §14, §15. |
| `qc_exclude_cinema_acdc.csv` | record | The 23 subjects removed in v3: `id, section, failure, verified_by`. |
| `pooled_curated_v2.txt` | superseded (kept) | Every result before 2026-12-15 (n = 90 val / 180 test). THE split until v3. 898 misalignment-curated subjects, re-split 628/90/180 so train/val/test share one (source, vendor, centre, pathology) composition; Canon + CMRx25 Center012 (Philips) are unseen-vendor holdouts (val/test only). Built by `tools/build_curated_split_v2.py`. docs/97. |
| `miitt_eval.txt` | eval-only | All 13 MIITT gated SAX subjects under `[val]` — a HELD-OUT dataset for the v2 series (paired real-time scans). Never add to a pool. |
| `ocmr_eval.txt` | eval-only | 8 OCMR gated SAX stacks, all under `[val]`. Never trained on; never add to a pool. docs/79. |
| `overfit_1.txt`, `tiny_10_2.txt` | utility | 1-subject overfit (train = val) and 10/2 quick-iteration splits drawn from v2 train/val in-section (no eval-subject leak). Live-format successors of the archived `overfit_p001` / `tiny_10_2`. |
| `manifest.csv` | metadata | One row per subject (vendor, centre, pathology, geometry, `split` = pooled.txt section, `split_curated_v2` = v2 section). |
| `_archive/` | record | Superseded splits: `pooled.txt` (pre-curation 1337-subject pool, every pre-2026-09-11 run), `pooled_curated_v1.txt` + `_manual_overrides.csv` (curation before the re-split), `pooled_uncurated_ablation.txt` (uncurated ablation arm, val/test identical to v2), `pooled_miitt.txt`; and pre-pooling files (`random_8_1_1`, `cmrx24only`, `default`, `overfit_p001`, `tiny_10_2`) in the old bare-id format. |
