# Data provenance and validity notes

These notes document what the **supplied files** (paper PDF, Kaggle notebook, run logs, figures) actually support. Each point cites where it was observed, so it can be checked or corrected by the authors.

## 1. Three versions of the results exist

| Source | Test acc. | Test AUC | Sensitivity | Specificity | 5-fold CV AUC |
|---|:--:|:--:|:--:|:--:|:--:|
| Paper PDF (v1 run) | 0.8683 | 0.9253 | 0.7808 | 0.9059 | 0.9929 ± 0.0036 |
| Notebook log (v2 run, `logs/run_output_v2.txt`) | 0.9753 | 0.9927 | 0.9589 | 0.9824 | 0.9961 ± 0.0031 |

The v2 run uses a different fusion head (modality-aware capsules, margin loss, normalised capsule norms), restores the epoch-15 weights (the paper restores epoch 1), and has 32,153,088 parameters (paper: 32,376,384). The supplied figures `08`–`11`, `17` and `18` come from the **v2** run; the PDF describes the **v1** run. The two should not be mixed in one document.

## 2. Observations that limit how the results can be interpreted

**2.1 The clinical "Down syndrome" class is synthetic.**
`ObjectDetection.xlsx` contains 1,131 images, all labelled Healthy (notebook cell 6: *"All 1131 fnames belong to Standard/Healthy images (verified) → synthetic DS (1) generated clinically"*; log: *"Healthy samples from xlsx: 1131"*; figure `03` is titled *"Healthy vs Synthetic DS Distribution"*). The 1,131 DS rows are copies of randomly drawn healthy rows with literature-motivated rescaling (NT features × U(1.30, 1.55), IT × U(0.65, 0.85), CM × U(1.20, 1.50), nasal-bone size × U(0.40, 0.75), nasal-bone presence redrawn with p = 0.35) plus Gaussian noise. The paper describes this branch as "annotation-derived measurements" balanced by SMOTE. Consequences: the clinical-only result (AUC 0.9991 in v2) measures how well a network recovers the generator's rules, not Down syndrome biology, and SHAP rankings on this branch reflect which features were rescaled.

**2.2 Near-duplicate leakage across splits in the clinical branch.**
Synthetic DS rows are perturbed copies of healthy rows, and the combined set is standardised and randomly split afterwards (cells 6–7). A healthy row and its perturbed "DS twin" can fall on different sides of the split. In v2, SMOTE is a no-op (log: `791 → 791`) because the set was already balanced.

**2.3 Multimodal samples are pseudo-pairs, not patients.**
Face, ultrasound and clinical samples come from unrelated sources and are paired only by class label (cell 9). The fused model therefore never sees a patient-level combination of modalities, and the fused score cannot be read as multimodal evidence about one person.

**2.4 The fused model does not beat its best single branch.**
Paper Table 12: every single-branch row has higher accuracy, F1 and AUC than the full model (e.g. clinical-only 0.9943 AUC vs 0.9253). v2 log: clinical-only 0.9991 AUC vs full 0.9927. The paper's statement that DeLong tests show significantly *better* AUC for the full model (ΔAUC +0.047 vs face-only, etc.) is inconsistent with these tables.

**2.5 Several reported analyses have no supporting code or output in the supplied files.**
The notebook and logs contain no implementation or output for: the **85.7%** Grad-CAM localisation accuracy (no expert annotations or IoU computation), the **87%** LIME regional consistency, the **DeLong** tests, or the **bootstrap** confidence interval.

**2.6 The Grad-CAM figure shows no attention maps.**
In `figures/12_gradcam_ultrasound.png` the "Heatmap" row is uniform blue. The notebook falls back to an all-zero heatmap if Grad-CAM raises an exception (`heatmap = np.zeros((7, 7))`), which would produce this. The figure therefore does not support the claim that Grad-CAM highlights the NT region or nasal bone.

**2.7 Ultrasound source confound (not examined).**
The log shows the ultrasound subsets: Set 1 contains only Healthy (812); Set 2 contains DS 311 / Healthy 249; plus an external test set (DS 92 / Healthy 64) and an internal test set (DS 84 / Healthy 72). The notebook pools and re-splits randomly, so scanner or subset identity may correlate with the label. The same applies to the merged face dataset (age, image source and photo style were not controlled).

**2.8 Single run.** Test metrics come from one seed and a 243-pair test set (73 DS).

## 3. Paper text issues noticed while documenting

- Figure numbers are out of order (Figure 8 appears first; the architecture is referred to as "Figure 6" but is Figure 10); Figure 12 is cited for ROC curves of all single branches, which it does not show.
- Reference list: [10] and [11] are missing; several entries are duplicated ([8]=[16], [4]=[18], [13]=[37], [15]=[39], [17]=[30], [31]=[41], [33]=[35]); [23] (PyTorch), [24] (GANs) and [25] (ResNet) do not support the statements they are attached to (the work uses TensorFlow/Keras, and ImageDataGenerator-style augmentation); [29] is cited for CLAHE tiling but is a nuchal-translucency paper.
- The 28.9% DS fraction of the ultrasound set is described as "reflecting the epidemiological prevalence of trisomy 21"; it reflects the composition of the source dataset (prevalence is about 1 in 700).
- Eq. 1 presents Gaussian denoising as a learned pixel-wise reconstruction loss; the filter is fixed pre-processing.

## 4. Suggested fixes before the results are cited or the repo is promoted

- [ ] State plainly in the paper and README that the clinical DS class is synthetic, or replace it with real DS measurements.
- [ ] If synthetic data are kept, generate them **after** splitting, per split, and never place a healthy row and its perturbed copy in different splits.
- [ ] Use patient-level paired data, or describe the model as modality-wise training with decision-level fusion and drop multimodal-benefit claims.
- [ ] Report one coherent run (v1 or v2) in the paper; align tables, figures and text.
- [ ] Either add the code and outputs for the 85.7% localisation, 87% LIME consistency, DeLong tests and bootstrap CIs, or remove those claims.
- [ ] Regenerate the Grad-CAM figure with working heatmaps (check the fallback path).
- [ ] Add multiple seeds and an independent external test set; check subset/source leakage in the ultrasound and face data.
- [ ] Correct figure numbering and the reference list.
