# Notebook v2 data and validity notes

This note covers only the matched v2 evidence: `notebook/deep_ds_pipeline_v2.ipynb`, `logs/run_output_v2.txt`, and the corresponding v2 figures. Other-version artifacts are excluded from these results. The artifact paths below are relative to `Deep-DS-Multimodal-Down-Syndrome-Screening/Deep-DS-Multimodal-Down-Syndrome-Screening/`.

## 1. Matched v2 results

| Evaluation | Samples | Accuracy | DS F1 | AUC-ROC | Sensitivity | Specificity |
|---|---:|---:|---:|---:|---:|---:|
| Hold-out split | 243 pseudo-pairs (73 DS, 170 Healthy) | 0.9753 | 0.9589 | 0.9927 | 0.9589 | 0.9824 |
| Five-fold CV | 1,618 pooled pseudo-pairs (487 DS, 1,131 Healthy) | 0.9709 ± 0.0159 | 0.9499 ± 0.0281 | 0.9961 ± 0.0031 | 0.9241 | 0.9912 |

The hold-out confusion matrix is 167 TN, 3 FP, 3 FN, and 70 TP. The v2 model has 32,153,088 parameters and restores weights from epoch 15. The v2 ablation log reports AUC 0.9738 (face), 0.9792 (ultrasound), 0.9991 (clinical), and 0.9927 (full model).

## 2. Dataset limitations

### 2.1 The clinical DS class is synthetic

The notebook verifies that all 1,131 source workbook images are Healthy. It creates DS rows by rescaling Healthy clinical-feature rows and adding noise; these are not measurements from people with DS. The synthetic rows are created before train/validation/test splitting, so a Healthy row and its perturbed DS copy can end up in different partitions. This is near-duplicate leakage.

SMOTE is applied to the already balanced v2 clinical training split and changes nothing: the log reports 791 samples per class before and after resampling. The clinical-only score and SHAP values therefore reflect the engineered class-generation rules, not Down syndrome biology.

### 2.2 The modalities are class-matched pseudo-pairs

Face, ultrasound, and clinical samples come from separate sources. The notebook pairs them by class label, using random matching with replacement where needed; it does not pair measurements from the same patient. The 243-row hold-out split contains 73 DS and 170 Healthy pseudo-pairs, so the scores do not establish patient-level multimodal performance.

### 2.3 The CV folds include hold-out samples

The v2 notebook pools train, validation, and hold-out arrays before applying five-fold `StratifiedKFold`. Thus, hold-out samples appear in the CV folds. Report the CV numbers as internal, non-independent CV, not as confirmation independent of the hold-out result.

## 3. Analyses not supported by the matched v2 artifacts

- **DeLong comparisons:** no reproducible DeLong implementation or output is present.
- **Bootstrap confidence intervals:** no bootstrap implementation or output is present.
- **Grad-CAM localization score:** the log records failures for all four displayed test examples, and the saved heatmap figure is blank. The repository has no expert landmark annotations or IoU calculation.
- **LIME consistency percentage:** the repository includes example explanations, but no per-image consistency definition, calculation, or output.
- **SHAP interpretation:** the v2 figures rank features for the synthetic clinical labels; they do not establish real-world DS biomarkers.

## 4. Scope of valid conclusions

- The reported scores describe one v2 run on internal, class-matched samples; they are not clinical-validation results.
- Clinical-only performance is not evidence of biological discrimination because its DS class is synthetic.
- Class-only pseudo-pairing does not demonstrate that fusion improves patient-level screening.
- CV is not independent of the hold-out set, and the experiment uses a single seed.
- The source datasets lack the patient-level and acquisition metadata needed to rule out source, scanner, age, or image-style confounding.

## 5. Evidence needed to strengthen the results

- Use real, labeled DS clinical measurements; if synthetic examples are retained for experimentation, generate them after splitting and keep each source row with its derived copies in one partition.
- Use patient-level paired data, or describe the work as class-matched modality experiments rather than patient-level multimodal screening.
- Keep the hold-out set out of CV and evaluate all branches on the same held-out cases before claiming fusion benefits.
- Implement and save the exact statistical analyses, including inputs and outputs, before reporting significance tests or confidence intervals.
- For Grad-CAM and LIME metrics, define the scoring protocol and archive expert annotations, per-case scores, and aggregation code.
- Run multiple seeds and independent external validation before making generalization or clinical-utility claims.
