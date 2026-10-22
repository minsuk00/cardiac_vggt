# R7 — Real-time cardiac MRI data and clinical validation targets

Scope: which real data can settle whether to pick real frames or synthesise, and what EF/volume agreement a reviewer would call clinically meaningful. "Verified" = read in the source (full text or abstract) during this sweep. "Unverified" = from memory or a search snippet only.

## 1. Real-time datasets: what exists and what is paired

| dataset | paired gated cine, same subject? | RT SAX stack | frames/slice | public? | status in repo |
|---|---|---|---|---|---|
| **Göttingen/Graz "cine + RT at rest and exercise"** (Schilling et al., Sci Rep 2024; [paper](https://www.nature.com/articles/s41598-024-54164-z), [arXiv](https://arxiv.org/html/2311.14049v3), [Zenodo 10117943](https://zenodo.org/records/10117943)) | **Yes**: 15 healthy volunteers (55±8 y), 3T Skyra. Each has a gated bSSFP SAX cine plus RT SAX at rest, ~110 bpm stress and max stress | yes, whole-heart SAX | 120–150 per slice at 33 ms (≈4–5 s, 3–4 beats at rest) | **CC BY 4.0, 9.1 GB** (images in BART format) | listed only in docs/132 as "2D, not isotropic". **Never used as an arbiter.** |
| MIITT (UMich, J. Hamilton) | yes: 10 volunteers + 3 patients, incl. 1 AF patient (docs/78, 87, 124) | yes, D=12–15 | ~180 | internal; no public release found | gated arm is **in the training pool** (docs/78) |
| OCMR v1 ([Chen 2020](https://arxiv.org/pdf/2008.03410), [AWS](https://registry.opendata.aws/ocmr_data/)) | **no**: in the repo's tally the gated `fs_*` and RT `us_*` scans come from different subjects (docs/06 §6). The paper counts 53 fully-sampled + 212 RT series | 10 clean SAX stacks after QC (docs/06) | R≈9 raw k-space; you reconstruct it yourself | CC BY-NC | Tier-C self-consistency only |
| Göttingen NLINV-Net radial RT (Blumenthal/Uecker 2024) | no | 68 volumes, Z=20–27 | 127 | yes | docs/16; self-consistency only |
| CMRxRecon 2023/24/25 ([2024 paper](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11199635/)) | n/a: cine is retrospectively ECG-gated | — | — | yes | training data |
| Elshibly 2025 RCT ([EHJ-IMP](https://academic.oup.com/ehjimp/article/3/1/qyaf042/8119382)): 202 patients, 28 arrhythmic | yes | yes | 30 retro-gated phases | "on reasonable request" | — |
| Watzke 2025 ([Sci Rep](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12572370/)): 56 healthy, breath-hold + free-breathing DL RT, 1.5T/3T rescan | yes | yes | — | availability not checked | — |

I found **no 2024–2026 public release** of paired RT + gated SAX stacks other than the Göttingen/Graz set. CMRxRecon2025 is multi-centre, multi-vendor, 5T and paediatric reconstruction, with no RT track ([summary](https://arxiv.org/pdf/2512.17137); verified from a secondary source only). A 2025 Zenodo radial/Cartesian cine set ([15236565](https://zenodo.org/records/15236565)) is 4-chamber only.

**What makes the Göttingen/Graz set the right arbiter (verified on the Zenodo page and in the paper):**
- **Manually corrected ED and ES contours on both the cine and the RT images**, plus a second observer on 5 volunteers and intra-observer re-reads.
- **Per-slice manually selected end-expiration ED/ES frame indices** for RT. This is exactly the human version of "pick the right real frame", so the selector/writer can be scored against what a human picks.
- nnU-Net masks (ACDC-trained) for both cine and RT.

Caveats:
- Healthy volunteers only.
- n=15 at rest.
- RT is radial NLINV at 3T, a domain shift from our Cartesian training data.
- Each slice has only 3–4 beats. That is between our N=12 and N=60 regimes, which is where the debate's dispute about short windows lives.
- Slice count is not stated anywhere I read. Check it after download.

## 2. Clinical agreement: RT vs breath-hold segmented cine

| study | n | LVEF bias (RT − seg) | other |
|---|---|---|---|
| Elshibly 2025, RCT, 3T ([PMC12041914](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC12041914/fullTextXML)) **verified** | 202 | **−1.52 pp** (95% CI −2.41, −0.64); ICC 0.85 | EDV +1.9 mL, **ESV +3.5 mL**, mass −6.8 g. EF ≤35% detection: sens 94%, spec 97%. Inter-observer ICC (EF) 0.98 |
| same study, **arrhythmia subgroup** | 28 | **−3.71 pp** (−7.14, −0.27); ICC 0.81 | ESV +7.4 mL |
| Goebel 2017, SPARSE-SENSE RT, **AF** ([doi](https://doi.org/10.1177/0284185116681037)) | — | EF n.s. | ESV +9 ± 15 mL (p=0.019). From abstract snippet only, unverified |
| Sparse RT, 50 patients ([PMC5032127](https://pmc.ncbi.nlm.nih.gov/articles/PMC5032127/)) **abstract** | 50 | means 58.8 vs 60.3% (≈ −1.5 pp, p=0.09) | ESV +2.5 mL, mass −6 |
| REGAIN RT ([Radiology 2023](https://pubs.rsna.org/doi/full/10.1148/radiol.222878)) | — | ≈ +1 pp, LoA ≈ −6 to +7 pp (search snippet, unverified) | |
| Spiral RT, 32 patients (11 arrhythmic) ([PMC9025940](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC9025940/fullTextXML)) **verified** | 32 | Bland-Altman done in sinus rhythm only | in arrhythmia, segmented cine underestimated ESV and overestimated EF vs echo; volumes wrong in 63% of arrhythmic patients |

**Consistent pattern:**
- RT underestimates EF by about 1.5 pp and overestimates ESV by 2–4 mL, because of temporal blurring at end-systole.
- The gap doubles in arrhythmia (−3.7 pp).
- EF limits of agreement are roughly ±6–7 pp.

**Noise floors that define "interchangeable":**
- **Inter-observer on cine** (Bai 2018, UK Biobank, n=50, as tabulated in Schilling 2024, verified): |ΔEF| = **3.0 ± 2.4 pp**, |ΔEDV| = 8.8 mL, |ΔESV| = 6.7 mL.
- Schilling 2024: nnU-Net vs manual on **RT at rest**: EF MAE **2.6 pp**, EDV 2.9 mL, ESV 3.5 mL. Under exercise: 3.6 pp (abstract, verified).
- Interstudy (scan–rescan) smallest detectable EF change ≈ **6 pp**; interstudy LoA ≈ −5.2 to +6.3 pp ([PMC4628481](https://pmc.ncbi.nlm.nih.gov/articles/PMC4628481), search snippet). Grothues 2002 ([PMID 12088775](https://pubmed.ncbi.nlm.nih.gov/12088775/)) is the classic reference that CMR is more reproducible than echo; I did not get its numeric SDs.
- Expert-vs-novice inter-observer LoA can reach ±11 pp (search snippet).
- **No society defines a formal EF minimal clinically important difference.** Two numbers are used instead: the cine inter-observer MAE of ~3 pp, and the clinical decision thresholds of 35/40/50% EF. Elshibly's sample-size equivalence margin was ±1 pp, which is very strict.

**SCMR 2020 protocols ([Kramer, JCMR 22:17](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC7038611/fullTextXML), verified):**
- RT cine is the standard fallback "for patients with irregular rhythms or inability to breathhold".
- Temporal resolution: ≤45 ms for segmented cine; "≤60 ms between phases is preferable" for RT.

## 3. How arrhythmic beats are handled clinically

- **Segmented/retrospective gating.** Arrhythmia rejection keeps only beats whose R-R falls inside a window, typically with reacquisition. Rejected beats lengthen the breath-hold. The method fails with many irregular beats or missed R-waves ([ISMRM, Houston Methodist notes](https://learn.houstonmethodist.org/sites/default/files/LV%20and%20RV%20Function.pdf)). The result is an "average typical beat", and AF ventricles still blur.
- **RT clinical reading.** A reader picks ED/ES frames by eye, per slice, at end-expiration (exactly as in Schilling 2024). Implicitly, this mixes beats across slices.
- **Beat-resolved RT.** Contijoch 2015 ([PMC4328715](https://pmc.ncbi.nlm.nih.gov/articles/PMC4328715/)) sorts beats by their own R-R and the preceding R-R. In one PVC patient, EF ranged 15–70% depending on beat morphology. Their conclusion: cine "even with perfect arrhythmia rejection" misses function in arrhythmia.
- **Echo guidance for AF.** Average EF over ≥5 beats (Lang 2015, cited in docs/117; not re-checked here).

Implication: in AF there is **no single true EF**. A reference-conditioned method reconstructs the beat the reference frame belongs to. Validation should therefore be **per-beat** or **beat-averaged**, never against a gated cine taken as truth.

## 4. Takeaways for this project

**Arbiter.**
1. **Primary: the Göttingen/Graz paired set (Zenodo 10117943).** It is public, CC BY, in-subject paired, and has expert ED/ES contours on both sequences plus human end-expiration frame picks. **Download it and make it the Tier-A real test.** It is out-of-distribution for every checkpoint, so leakage is impossible.
2. **Secondary: MIITT.** It is the only source with patients and AF. It is leaky, because MIITT gated scans are training subjects in the miitt-pooled arm (docs/78). Use only checkpoints trained without MIITT, or MIITT val subjects. Its n=13 is too small to stand alone.
3. **OCMR and NLINV-Net radial.** These have no paired gated scans, so use them for self-consistency and qualitative checks only.

**Target numbers.**
- **Our current EF MAE of 3–4 pp (simulated) is borderline.** If differences are unbiased and roughly normal, MAE ≈ 0.8·SD (my arithmetic, not measured). That puts our implied LoA at about ±7.5–10 pp, against roughly ±6–7 pp for clinical RT vs cine.
- Credible targets against breath-hold cine EF:
  - |bias| ≤ 2 pp
  - EF MAE ≤ 3 pp (the cine inter-observer level, matching nnU-Net on RT at 2.6 pp)
  - LoA within ±7 pp
  - EDV/ESV MAE ≤ ~9 / 7 mL (inter-observer)
- The decisive comparator is **not** gated cine itself. It is the **clinical RT reading of the same RT data**, meaning human end-expiration ED/ES contours, which are provided. The method earns its place if it agrees with cine **at least as well as the human RT read does**, and gives a full 3D, 12-phase cine that the RT read cannot.

**Protocol reviewers would accept.**
1. **Inputs.** Rest RT SAX, all frames (N≈120–150/slice), plus a truncated arm at N=12 consecutive frames to settle the short-window dispute. Reference frame = the human-picked end-expiration ED frame (and ES frame) of the mid slice.
2. **Methods, all with the same nnU-Net segmentation:**
   - (a) human RT read, using the provided contours
   - (b) naive stack, frame f per slice
   - (c) selector (pick the right frame)
   - (d) writer
   - (e) latent fusion
   - (f) the proposed gate-then-gather
   - (g) oracle pick, using the human end-expiration indices
3. **Metrics, vs gated cine manual contours:**
   - EDV, ESV, SV, EF, LV mass, each with bias ± SD and Bland-Altman LoA with 95% CIs
   - ICC(2,1)
   - TOST equivalence on EF with a pre-registered ±3 pp margin
   - classification agreement at EF 35/50%
   - Report both nnU-Net and manual contours on the reconstructions, so a segmentation error is not counted as a reconstruction error.
4. **Image fidelity (secondary).**
   - Held-out-frame re-projection error: a data-consistency check that needs no ground truth.
   - Per-voxel provenance coverage.
5. **n.** n=15 gives wide CIs on the LoA. The SE of an LoA is ≈ √(3/n)·SD ≈ 0.45·SD, so the 95% CI is about ±0.9·SD (standard Bland-Altman approximation). Pool Göttingen (15) + MIITT non-leaky subjects + exercise levels as separate strata (rest 15, stress 15, max 12). Report per stratum, and say plainly that n<30 supports agreement estimation, not equivalence claims. For an equivalence claim, a prospective set of ≥40–60 including arrhythmic patients is needed, matching Elshibly's subgroup sizes.
6. **AF.**
   - Per-beat EF against the per-beat human RT read: pick the same beat in every slice, using the reference frame's beat.
   - Beat-averaged EF over ≥5 beats.
   - Never score AF against gated cine as truth (docs/110 §3 already reached this).
