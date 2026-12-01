# Data provenance and validity notes

These notes compare the final paper, `paper/Paper of Multimodal DS Detection Full Report!!!.pdf`, with the notebook, logs, and figures supplied in the project. Paper page numbers below refer to that 37-page PDF. Artifact paths such as `paper/`, `notebook/`, `logs/`, and `figures/` are relative to `Deep-DS-Multimodal-Down-Syndrome-Screening/Deep-DS-Multimodal-Down-Syndrome-Screening/` in the repository.

## 1. Final-paper results and the notebook run are different

| Source | Test set | Accuracy | DS F1 / sensitivity | Specificity | Test AUC | 5-fold CV AUC |
|---|---:|---:|---:|---:|---:|---:|
| Final paper (v1; Table 6, p. 21) | 243 (73 DS, 170 Healthy) | 0.8683 | 0.7808 | 0.9059 | 0.9253 (95% CI 0.9104–0.9402) | 0.9929 ± 0.0036 |
| Notebook log (v2; `logs/run_output_v2.txt`) | 243 pseudo-pairs | 0.9753 | 0.9589 | 0.9824 | 0.9927 | 0.9961 ± 0.0031 |

These are not results from one run. The final paper reports v1 (32,376,384 parameters; best weights from epoch 1). The supplied notebook/logs report v2 (32,153,088 parameters; modality-aware capsules and margin loss; best weights from epoch 15). Keep the results and figures attributed to their own version.

## 2. Data and evaluation risks

### 2.1 The clinical DS class is generated, not observed

The final paper (pp. 9–10) describes 9,433 bounding-box records from 1,131 ultrasound images, then says SMOTE produced 1,131 DS and 1,131 Healthy clinical samples. In the supplied notebook, all 1,131 source images are verified as Healthy. The clinical DS rows are generated from rescaled copies of Healthy rows with added noise; they are not measurements from people with DS. SMOTE is applied to the already balanced training split and is a no-op in the v2 log (791 samples per class before and after).

The notebook creates these synthetic copies before the train/validation/test split. A Healthy record and its perturbed DS copy can therefore land in different splits, creating near-duplicate leakage. Clinical-only scores and SHAP rankings measure recovery of the synthetic generation rules, not clinical discrimination or Down syndrome biology.

### 2.2 The multimodal rows are pseudo-pairs

The face, ultrasound, and clinical samples come from separate sources. The notebook pairs them by class label using random matching (with replacement where needed), not by patient identity. The 243-row test set contains 73 DS and 170 Healthy pseudo-pairs. It cannot establish performance on three modalities measured for the same person.

### 2.3 The reported cross-validation reuses the hold-out data

The final paper reports five-fold CV on 1,618 samples. Notebook cell 19 builds that pool by combining the train, validation, **and test** pseudo-pairs, then runs `StratifiedKFold` over the full pool. Consequently, the CV folds are not independent of the reported hold-out test set; CV is not an independent confirmation of the hold-out result.

### 2.4 The paper's own ablation table contradicts its fusion-superiority claim

Final-paper Table 12 (p. 29) reports AUCs of 0.9786 (face), 0.9758 (ultrasound), and 0.9943 (clinical), versus 0.9253 for the full model. It also reports higher accuracy and F1 for every single-branch model than for the full model. Yet the paper claims DeLong-confirmed superiority for fusion and gives positive AUC differences (+0.047, +0.050, +0.032; p. 0.031, 0.018, 0.041). Those positive differences do not agree with the table's reported AUCs. The table also compares single branches evaluated on their own datasets with the full model evaluated on a joint, imbalanced test set, so those comparisons are not like-for-like.

The v2 log shows the same broad pattern: clinical-only AUC 0.9991 versus full-model AUC 0.9927. The supplied numbers do not support a claim that fusion beats the best individual branch.

## 3. Final-paper claims not reproducible from the supplied artifacts

The final paper (pp. 25–26) reports a bootstrap 95% test-AUC interval, three significant DeLong comparisons, 85.7% Grad-CAM localization against expert landmarks, and 87% LIME regional consistency. The paper describes these analyses, but the supplied notebook/logs do not include corresponding implementations or reproducible outputs (bootstrap resamples, paired predictions for DeLong, landmark annotations/IoU results, or the per-image LIME consistency calculation), so the claims cannot be independently checked from this repository.

The notebook log records Grad-CAM failures for all four displayed test examples; the saved `figures/12_gradcam_ultrasound.png` has blank heatmaps. This does not support the paper's localization claim. The supplied LIME material is an example figure, not a reproducible 87% consistency analysis. The paper's SHAP ranking also needs to be distinguished from the v2 figures, which show different feature rankings; in either case, the clinical branch is synthetic.

## 4. Other interpretation limits and paper inconsistencies

- The paper treats the ultrasound dataset's 28.9% DS share as epidemiological prevalence (p. 9). It is the composition of that source dataset, not an estimate of population prevalence.
- The paper describes standardized imaging and demographic diversity, but its limitations section (p. 33) says demographic, gestational-age, scanner, and acquisition metadata are unavailable. Those generalizability claims are therefore not established by the supplied data.
- The paper's limitations mention the small DS-positive test subset (n = 73), missing source metadata, and lack of prospective validation, but do not disclose the synthetic clinical labels or class-only pseudo-pairing.
- Figure references are inconsistent: the methodology is labeled Figure 8 before Figures 1–2; the architecture is Figure 10 but is referred to as Figure 6; Figure 12 is cited as showing all branch ROC curves, while its caption describes the full-model test evaluation.
- Equation 1 presents Gaussian denoising as a learned reconstruction objective. In the supplied notebook it is fixed image preprocessing, not a trained denoising objective.
- The final paper's reference list skips [10] and [11] and repeats several entries: [8]/[16], [4]/[18], [13]/[37], [15]/[39], [17]/[30], and [31]/[41]. It also cites PyTorch for reproducibility in a TensorFlow/Keras workflow, GANs for `ImageDataGenerator` augmentation, and ResNet for pixel rescaling.
- Test metrics come from one run and a small pseudo-paired test set; neither the paper nor the supplied notebook establishes prospective clinical validity.

## 5. Before citing or promoting these results

- Label the clinical DS examples as synthetic wherever the dataset and scores are described; do not present them as observed DS measurements.
- Generate synthetic data only after splitting, and keep related source/copy records in the same partition.
- Use patient-level paired data or clearly limit the claims to class-matched pseudo-pairs.
- Keep the hold-out set out of cross-validation and compare branches on the same samples before making fusion-superiority claims.
- Provide the predictions, scripts, expert annotations, and calculation outputs needed to reproduce the confidence intervals, DeLong tests, and XAI metrics—or remove those claims.
- Reconcile the paper's tables, text, figure references, and bibliography; report one clearly identified run.
- Add multi-seed and external, multi-site validation before making generalization or clinical-utility claims.
