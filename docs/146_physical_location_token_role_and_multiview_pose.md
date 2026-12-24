# 146 — The physical-location (z) token: what it does, whether it is needed, and how to generalise it to LAX / multi-view

> **TL;DR & takeaway** (2026-12-10; code read + re-scoring of existing ablation outputs + a short literature check; nothing trained, no code changed.)
> - **Status: FUTURE TODO, parked (user, 2026-12-10).** §5–7 (LAX / multi-view pose) are to be picked up together with
>   isotropic reconstruction (docs/132). They are not current work. Tracked in docs/36.
> - **What it is.** The paper's *physical-location token* is the code's `ZIndexEmbedder`
>   (`vggt/models/aggregator.py:26`). It Fourier-embeds the slice's through-plane position `z_mm / 90` and passes it
>   through a Linear layer (8k params). The result is **added** to the slot's `camera_token`, which also carries the
>   reference-state marker.
> - **The model does not need it on SAX (measured).** The L2 rebuttal arm `noztoken` was retrained from scratch without the
>   token. With no token the model has *no* position information: the non-reference slots are shuffled and RoPE is
>   in-plane only. It still matches the paper model:
>   - respiratory EPE 0.873 vs 0.876 mm (af12, n=180; paired Δ −0.004 mm, worse in 41 % of subjects);
>   - slope 0.86 vs 0.86;
>   - EF error 7.3 vs 7.5 pp (paper revision text);
>   - only PSNR drops, −0.3 dB (lower in 77 % of subjects).
>
>   Removing cross-slice attention instead gives EPE 2.08 mm and EF error 37 pp. **Breathing correction comes from
>   slices attending to each other, not from the token.**
> - **Why it is not needed (argument, not measured).** Position also enters on the *output* side:
>   `world_points = scanner_coords + Δ`, where `scanner_coords` holds the true acquisition z. The splat therefore puts
>   every slice on its plane, and the model only predicts the correction Δ.
> - **"No token is better" is NOT supported.**
>   - The token carries the scanner position, which is exact and is not blurred by breathing. Breathing ambiguity
>     lives in Δ.
>   - Removing it gains nothing and costs 0.3 dB. That is one seed per arm (docs/133/143: seed noise matters), and it
>     was tested in-distribution only.
>   - Recommendation: keep it, and reword the paper's justification (§4).
> - **For LAX / other orientations, a scalar z is not enough.**
>   - A slice needs a full 6-DoF pose (origin + two in-plane axes) in one shared frame. Clinically the plane is fixed
>     within a cine series; it differs between views and between patients (§5).
>   - Recommended input encoding: a **per-patch 3D position embedding**. Fourier-embed the mm position of each patch
>     centre, pass it through a zero-initialised Linear, and add it to the patch tokens. SAX becomes the special case.
>   - Keep the output-side `scanner_coords` in all cases.
>   - **Side finding:** the current token's finest Fourier period is **45 mm**, coarser than the 8–12 mm slice pitch.
>     Any per-patch version needs periods down to about 10 mm.

## 1. What the token is (code ↔ paper)

| Paper (`_paper/sections/method_lx.tex:63-112`, same in `section-revision/`) | Code |
|---|---|
| physical-location token `t_i^g = Linear(γ(z_i))` | `ZIndexEmbedder` (`aggregator.py:26-42`), `nn.Linear(7 → 1024)` |
| γ = `[z, sin/cos(πz), sin/cos(2πz), sin/cos(4πz)]` | `num_freqs=3`, `sin/cos(2**i · π · z)` (identical) |
| reference-state token `e_ref` / `e_other` | VGGT's native two-token `camera_token` (index 0 = slot 0, 1 = rest) |
| `t_cond = t_g + t_r` | `camera_token + self.z_embedder(z_indices_flat)` (`aggregator.py:240`) |

The value fed in is `z_norm = (z_i − (D−1)/2) · dz / Z_HALF_MM`, with `Z_HALF_MM = 90` (`mri_dataset.py:30`, `:546`). It is physical mm, centred on the stack and shared across subjects regardless of `D` / `dz`.

**Paper/code mismatches** (minor; worth one line each in the paper):
- The paper concatenates `[t_cond; t_I]`. The code also inserts VGGT's 4 register tokens between them (`aggregator.py:245`).
- The paper does not state the `z_mm / 90` normalisation. The Fourier periods depend on it.

**Fourier periods (computed).** With `z = z_mm / 90`, `sin(2^i π z)` for i = 0, 1, 2 has periods 2, 1 and 0.5 in z units, i.e. **180, 90 and 45 mm**. The finest period is about 4–5× the slice pitch, so neighbouring slices are told apart almost only by the linear term. This may be part of why removing the token costs so little. That is a hypothesis and has not been tested.

## 2. Without the token the model has no position information at all

- **Slots are shuffled.** Slot 0 (the reference) stays fixed; all other slots are shuffled
  (`mri_dataset.py:478`, `rng.shuffle(tail)`).
- **No inter-slice positional encoding.** Global attention uses only the 2D in-plane RoPE `pos`
  (`aggregator.py:307-324`).
- **The ablation switch.** `use_z_token=False` skips the add at `aggregator.py:252`. This is in the rebuttal worktree
  (`vggt-rebuttal`, config `ablation_noztoken`, run `scratch/logs/205958660_final518_noztoken_curated898`).

The `noztoken` model therefore sees an unordered set of images plus a flag for which one is the reference. Any knowledge of which slice is apical or basal, or how far apart two slices are, has to be inferred from image content. **Not measured:** whether it actually reconstructs slice order internally. The decisive test is a linear probe of z from the `noztoken` model's tokens.

## 3. Ablation numbers

### 3.1 Breathing EPE, re-scored here

- **Source:** `vggt-rebuttal/evaluation/metric_results/test/_motion_epe/{af12,hrv12}/vggt_final518_{diff1000,noztoken,frameonly}_ep300.json`.
- **Metric:** per-slice through-plane `dz` (prediction vs applied shift). EPE = mean |pred − applied| per subject, then
  averaged over subjects. Slope is fitted on the pooled slices.

| af12, n = 180 | EPE mean (mm) | median | p90 | slope | r |
|---|---|---|---|---|---|
| paper model `diff1000` | 0.876 | 0.765 | 1.48 | 0.860 | 0.975 |
| **no z-token** | **0.873** | 0.720 | 1.58 | 0.859 | 0.969 |
| no cross-slice attention `frameonly` | 2.078 | 1.845 | 3.49 | 0.581 | 0.805 |

Paired against `diff1000`, by subject:

| Arm | Rhythm | Paired Δ EPE | Wilcoxon p | Subjects worse |
|---|---|---|---|---|
| `noztoken` | af12 | −0.004 mm | 0.027 | 41 % |
| `noztoken` | hrv12 | −0.003 mm | 0.054 | 40 % |
| `frameonly` | af12 | +1.20 mm | 5e-30 | 94 % |
| `frameonly` | hrv12 | +1.18 mm | 3e-30 | 95 % |

**Caveat.** These absolute values (0.876 / 2.078) differ from the paper revision's (0.917 / 2.284). The paper's aggregation is probably different, for example excluding the reference slot or using a different result file (`*_4gpu_v2`). This was not checked. Arm-to-arm conclusions agree under both.

### 3.2 EF and PSNR (from `_paper/section-revision/exp-revision.tex:248`, not re-scored here)

| Arm | EF error | EPE | Other |
|---|---|---|---|
| no physical-location token | 7.3 pp (vs 7.5) | 0.915 mm (vs 0.917) | PSNR −0.3 dB, lower in 77 % of subjects, p < 1e-15 |
| no cross-slice attention | 37.2 pp | 2.284 mm | in-plane heart deformation 1.584 → 0.915 mm |
| reference-state token removed at test time | 48.5 pp | — | — |

### 3.3 docs/126: how the full model uses the token

- **The model reads the token, but one-sidedly.** Labelling a slice 24 mm too low yields a +15.0 mm correction;
  labelling it too high yields ≈0. This matches the training prior d_SI = A·sin⁶ ≥ 0.
- **A one-pitch shift is poorly recovered.** It duplicates the neighbouring plane's content, so image content alone
  cannot tell the two planes apart. In principle this is where an exact position input is needed.

## 4. Is the token needed? Interpretation

- **The token carries scanner position, not anatomical position.** The scanner position of each plane is known exactly
  from the header, breathing or not. Breathing makes ambiguous *which anatomy* lies on that plane. That ambiguity is
  Δz = (anatomical position implied by content) − (scanner position), which is exactly what the model predicts. The
  token supplies the reference point Δ is measured from; it is not a noisy label.
- **The evidence supports "not necessary in-distribution", not "harmful".** If the token misled the model, removing it
  would help. It does not: EPE and EF tie, and PSNR drops 0.3 dB.
- **Open caveats:**
  - one training seed per arm (seed-level EF noise is 0.2–2 pp, docs/133, docs/143);
  - test pitches lie inside the training distribution;
  - not tested on cases where content is ambiguous: large breaths, unseen pitch, missing slices, one-pitch shifts.
- **Recommendation:** keep the token. It costs about 8k params. Reword the paper's motivation: the current "a slice
  index does not reflect physical spacing" is weak given the ablation. Suggested framing: *the token supplies the
  exact acquisition (scanner) position, the reference from which the predicted displacement is measured; it is not
  required in-distribution (Table X) but gives +0.3 dB.*
- **To settle it:** (a) a second training seed of `noztoken` vs `diff1000`; (b) both arms on a stress set with
  one-pitch shifts, large breaths and out-of-distribution pitch (e.g. MIITT, dz = 10 mm).

## 5. LAX: what changes clinically (literature check)

- **Within one cine series the plane is fixed.** Every frame of a standard breath-hold or real-time cine uses one
  prescribed plane; DICOM `ImageOrientationPatient` is constant within a series. This is general knowledge and was
  not re-checked in this session. The heart moves *through* the fixed plane: the mitral valve moves in and out of a
  long-axis or valve plane during the cycle (Seemann et al. JCMR; MVnet, Gonzales et al. JCMR 2021).
- **The plane changes during a series only in specialised sequences:**
  - *slice-following* sequences, mostly valve-flow research, move the slice position per cardiac phase from a
    tracked valve plane;
  - *interactive real-time* imaging, where the operator moves the plane during scanning like an echo probe (fetal
    real-time cardiac MRI, ISMRM 2017; Siemens IFE prototype).
- **Between views.** The standard function protocol is 3 LAX planes (2/3/4-chamber) plus 10–14 SAX slices (SCMR 2020
  update). Each LAX view is a single plane with its own orientation: 4ch through the apex and mitral-valve centre; 2ch
  perpendicular to 4ch through the apex and mitral centre. Research protocols use radial LAX stacks rotated about the
  LV long axis (e.g. 18 slices, Leng et al. Sci Rep 2018).
- **Between patients.** Planes are prescribed by hand on each patient's anatomy, so a "4ch" plane has a
  patient-specific orientation in scanner coordinates. This follows from how planes are prescribed; no measured
  angle distribution was found.

**Implication.** Pose is per series (per slot) and constant over its frames. It must be given as actual geometry, not a learned per-view-type embedding.

## 6. What pose information LAX needs

- **SAX needs only z because of the frame we use.** In the SAX-stack frame every slice shares the normal (the z axis)
  and the in-plane axes (the canonical 256×256 grid). Only z varies.
- **A general slice needs a 6-DoF pose:** origin `o` and in-plane axes `u`, `v` (normal `n = u × v`). Pixel
  `(px, py)` sits at `o + px·u + py·v`.
- **"Orientation + z" is not enough.** LAX has no z of its own, and the in-plane placement and rotation also differ.

**Where pose is used, and the options.**
- **Output side (`scanner_coords + Δ` → splat): keep it.** It is exact, it comes free from the header, and it fixes
  the gauge.
  - `scanner_coords` is already a per-pixel 3-channel map and `splat_to_volume` accepts arbitrary 3D points, so this
    side generalises as is.
  - `scanner_coords` must be computed from the full pose in a shared world frame. Today x/y are index-normalised and
    only z is physical.
- **Input side (token): optional; decide by experiment.** On SAX it was unnecessary (§3). On LAX the model would have
  to find LAX↔SAX intersections from content alone, which is plausibly harder. Not measured.
- **No pose anywhere (frames only, VGGT-native) is not recommended.**
  - It is VGGT's original setting (images → poses + point maps), so it is not impossible.
  - It reintroduces the gauge problem: a global rigid motion of the output is unconstrained, so a frame convention
    and GT alignment are needed.
  - It discards exact information the scanner gives for free, and the information contract assumes it is known.
  - It cannot resolve content-ambiguous cases (the one-pitch shift).
  - Its only real use is data without geometry, e.g. CMRx LAX (docs/132 §3.3).

**Shared frame.** Two choices:
- *Patient LPS (mm)*: simplest, but the model must absorb patient-positioning variation.
- *SAX-stack frame*: SAX normal as z, stack centre as origin, LAX poses transformed into it. This extends the current
  convention and plausibly eases learning (untested), but requires a SAX stack.

## 7. Recommended input pose encoding (design; nothing implemented)

**Per-patch 3D position embedding** in place of the per-slot scalar z token:
1. Compute the per-pixel world position `p = o + px·u + py·v`. This is the same map as the output-side
   `scanner_coords`.
2. Average-pool it to the 37×37 patch grid to get patch-centre positions.
3. Embed with `γ(p)`, Fourier per axis. Pass through a **zero-initialised** Linear so training starts at the
   pretrained VGGT behaviour.
4. **Add** the result to the patch tokens.
5. Keep the reference-state marker on `camera_token` as now.

**Why per-patch rather than one 6-DoF token per slot.**
- Patches at the same 3D location get similar embeddings, so global attention can find LAX↔SAX intersections
  directly. With a per-slot pose the model would have to compose the rotation and translation itself.
- SAX is the special case: x and y are identical across slices and z carries what the current token carries.
- It is the MRI analogue of the per-pixel camera encodings (ray / Plücker maps) used in multi-view generation. That
  precedent is from background knowledge and was not re-checked here. A slice has no rays, so the 3D position itself
  plays that role.

**Details.**
- **Frequencies.** Extend down to about the patch footprint. A 518-px input with patch 14 gives 37 patches over
  358.4 mm, about 9.7 mm per patch, so the finest period should be around 10 mm. The current 45 mm is too coarse (§1).
- **Normalisation.** Use one physical constant for all three axes, like `Z_HALF_MM = 90`, so the same mm maps to the
  same value in every subject.

**Validation order.**
1. **SAX only:** replace the z token with the per-patch embedding and check that the paper numbers (EF, VTC, EPE) are
   unchanged.
2. **OCMR** (SAX + LAX with real geometry; only 8 gated exams with 4-D GT, docs/132): pose embedding on vs off.
   Expect weak power at this size.

**Prerequisite for training data.** CMRxRecon LAX has no geometry (docs/132). First check the raw `.mat` files for position and orientation tags (docs/132, next step 1).

## 8. Reproduction

Re-scoring in §3.1 was done from the `vggt-rebuttal` worktree root:

```python
import json, numpy as np
from scipy.stats import wilcoxon

def load(path):
    slices = json.load(open(path))["slices"]
    out = {}
    for subject, per_slice in slices.items():
        applied = np.array([x["applied"][0] for x in per_slice.values()])
        pred = np.array([x["pred"][0] for x in per_slice.values()])
        out[subject] = (applied, pred)
    return out

base = "evaluation/metric_results/test/_motion_epe"
R = {arm: load(f"{base}/af12/vggt_final518_{arm}_ep300.json")
     for arm in ["diff1000", "noztoken", "frameonly"]}
subjects = sorted(set.intersection(*[set(r) for r in R.values()]))
E = {arm: np.array([np.abs(r[s][1] - r[s][0]).mean() for s in subjects])
     for arm, r in R.items()}
print(E["noztoken"].mean(), E["diff1000"].mean(),
      wilcoxon(E["noztoken"] - E["diff1000"]).pvalue)
```

## Sources

- SCMR standardized protocols, 2020 update: https://link.springer.com/content/pdf/10.1186/s12968-020-00607-1.pdf
- LAX plane prescription: https://pmc.ncbi.nlm.nih.gov/articles/3851953
- Seemann et al., slice-following (JCMR): https://link.springer.com/doi/10.1186/s12968-021-00824-2
- MVnet, mitral valve plane tracking (JCMR 2021): https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8638514/
- Leng et al. 2018, radial LAX mitral annulus: https://www.nature.com/articles/s41598-017-18354-2.pdf
- Siemens IFE real-time plane manipulation: https://pmc.ncbi.nlm.nih.gov/articles/PMC3075622/figure/F4
- Fetal interactive real-time MRI, ISMRM 2017: https://cds.ismrm.org/protected/17MProceedings/PDFfiles/0553.html
