<div align="center">

<img src="Deep-DS-Multimodal-Down-Syndrome-Screening/Deep-DS-Multimodal-Down-Syndrome-Screening/assets/banner.png" alt="Deep-DS: multimodal explainable deep learning for Down syndrome screening" width="100%">

<br>

# Deep-DS

### A multimodal, explainable deep-learning pipeline for Down syndrome screening
**face images · prenatal ultrasound · clinical features · capsule-network fusion · SHAP / LIME / Grad-CAM**

<br>

[<img src="Deep-DS-Multimodal-Down-Syndrome-Screening/Deep-DS-Multimodal-Down-Syndrome-Screening/assets/badges/paper.png" alt="Paper" height="34">](Deep-DS-Multimodal-Down-Syndrome-Screening/Deep-DS-Multimodal-Down-Syndrome-Screening/paper/Paper%20of%20Multimodal%20DS%20Detection%20Full%20Report%21%21%21.pdf)
[<img src="Deep-DS-Multimodal-Down-Syndrome-Screening/Deep-DS-Multimodal-Down-Syndrome-Screening/assets/badges/notebook.png" alt="Notebook" height="34">](Deep-DS-Multimodal-Down-Syndrome-Screening/Deep-DS-Multimodal-Down-Syndrome-Screening/notebook/deep_ds_pipeline_v2.ipynb)
[<img src="Deep-DS-Multimodal-Down-Syndrome-Screening/Deep-DS-Multimodal-Down-Syndrome-Screening/assets/badges/logs.png" alt="Logs" height="34">](Deep-DS-Multimodal-Down-Syndrome-Screening/Deep-DS-Multimodal-Down-Syndrome-Screening/logs/run_output_v2.txt)

<p align="center">
<img src="Deep-DS-Multimodal-Down-Syndrome-Screening/Deep-DS-Multimodal-Down-Syndrome-Screening/assets/badges/python.png" alt="Python" height="22">
<img src="Deep-DS-Multimodal-Down-Syndrome-Screening/Deep-DS-Multimodal-Down-Syndrome-Screening/assets/badges/tf.png" alt="TensorFlow" height="22">
<img src="Deep-DS-Multimodal-Down-Syndrome-Screening/Deep-DS-Multimodal-Down-Syndrome-Screening/assets/badges/xai.png" alt="XAI" height="22">
<img src="Deep-DS-Multimodal-Down-Syndrome-Screening/Deep-DS-Multimodal-Down-Syndrome-Screening/assets/badges/capsule.png" alt="Capsule fusion" height="22">
<img src="Deep-DS-Multimodal-Down-Syndrome-Screening/Deep-DS-Multimodal-Down-Syndrome-Screening/assets/badges/status.png" alt="Status" height="22">
<img src="Deep-DS-Multimodal-Down-Syndrome-Screening/Deep-DS-Multimodal-Down-Syndrome-Screening/assets/badges/clinical.png" alt="Clinical use" height="22">
<img src="Deep-DS-Multimodal-Down-Syndrome-Screening/Deep-DS-Multimodal-Down-Syndrome-Screening/assets/badges/license.png" alt="License" height="22">
</p>

**Authors:** Mohd. Amjad Hossain · Md. Sadman Al Islam Shabab

<br>

**[✨ Overview](#overview) · [🧭 Design & pipeline](#pipeline) · [🗃️ Data](#data) · [📊 Results](#results) · [🔍 XAI](#xai) · [🔬 Claims vs evidence](#evidence) · [🗂️ Structure](#structure) · [🔁 Reproduce](#reproduce) · [🗺️ Roadmap](#roadmap)**

</div>

<br>

> [!WARNING]
> **Research prototype. Not a medical device and not validated for clinical use.** Please read [Read this before using the numbers](#caveats): the clinical-feature "Down syndrome" class in this pipeline is **synthetic**, and the three modalities are **pseudo-paired by class label**, not by patient.

---

<a id="overview"></a>

## ✨ Overview

Deep-DS explores whether three complementary data sources can be combined for Down syndrome (trisomy 21) risk classification, with explanations aimed at clinicians.

| | Modality | Source | Branch |
|:--:|---|---|---|
| 🙂 | **Facial images** (6,810) | merged Kaggle face dataset, 50 / 50 DS vs Healthy | VGG-16 (ImageNet) → GAP → Dense(512) |
| 🩻 | **Fetal ultrasound** (1,684) | "fetus framework" dataset, 487 DS / 1,197 Healthy | VGG-16 → Transformer attention → Dense(512) |
| 📏 | **Clinical features** (36-d) | bounding-box geometry of 9 fetal structures from `ObjectDetection.xlsx` | Dense(64→128) + BatchNorm |
| 🧲 | **Fusion** | 512 + 512 + 128 = **1,152-d** (paper v1) / modality-aware capsules (v2) | Capsule layer with dynamic routing → DS / Healthy |
| 💡 | **Explainability** | SHAP (clinical) · LIME (face) · Grad-CAM (ultrasound) | post-hoc |

<a id="pipeline"></a>

## 🧭 Design and pipeline

```mermaid
flowchart TB
    subgraph IN["📥 Inputs"]
        F["🙂 Face image<br/>224×224"]
        U["🩻 Ultrasound image<br/>224×224"]
        C["📏 36 clinical features"]
    end
    F --> PF["CLAHE · augmentation"] --> BF["VGG-16 → GAP → Dense 512"]
    U --> PU["CLAHE · Gaussian denoise"] --> BU["VGG-16 → Transformer → Dense 512"]
    C --> PC["standardise"] --> BC["Dense 64 → 128"]
    BF --> FU{{"🧲 Fusion<br/>1,152-d"}}
    BU --> FU
    BC --> FU
    FU --> CAP["Capsule layer<br/>dynamic routing"] --> OUT(["DS / Healthy"])
    BC -.-> X1["SHAP"]
    BF -.-> X2["LIME"]
    BU -.-> X3["Grad-CAM"]
    style OUT fill:#d4f4dd,stroke:#2e7d32,color:#111
    style FU fill:#e0f2f1,stroke:#00796b,color:#111
```

<details open>
<summary><b>🖼️ Methodology figure (updated)</b></summary>
<p align="center"><img src="Deep-DS-Multimodal-Down-Syndrome-Screening/Deep-DS-Multimodal-Down-Syndrome-Screening/figures/00_methodology_updated.png" width="95%" alt="Methodology"></p>
<sub><i>Illustrative schematic: its heatmap thumbnails are not model outputs (the notebook applies Grad-CAM to the ultrasound branch only). Actual XAI outputs are in the <a href="#xai">Explainability</a> section.</i></sub>
</details>

<a id="data"></a>

## 🗃️ Data

| Modality | Total | Class balance | Train / Val / Test |
|---|:--:|---|:--:|
| Face | 6,810 | 3,405 DS · 3,405 Healthy | 4,766 / 1,022 / 1,022 |
| Ultrasound | 1,684 | 487 DS (28.9%) · 1,197 Healthy | 1,178 / 253 / 253 |
| Clinical | 2,262 | 1,131 Healthy (from `.xlsx`) + **1,131 synthetic DS** | 1,582 / 340 / 340 |
| Multimodal pseudo-pairs | — | — | 1,132 / 243 / 243 (test: 73 DS · 170 Healthy) |

<table>
<tr>
<td align="center"><img src="Deep-DS-Multimodal-Down-Syndrome-Screening/Deep-DS-Multimodal-Down-Syndrome-Screening/figures/01_face_dataset_eda.png" width="100%"><br><sub><b>Face dataset</b></sub></td>
<td align="center"><img src="Deep-DS-Multimodal-Down-Syndrome-Screening/Deep-DS-Multimodal-Down-Syndrome-Screening/figures/02_ultrasound_dataset_eda.png" width="100%"><br><sub><b>Ultrasound dataset</b></sub></td>
</tr>
<tr>
<td align="center"><img src="Deep-DS-Multimodal-Down-Syndrome-Screening/Deep-DS-Multimodal-Down-Syndrome-Screening/figures/04_clahe_before_after.png" width="100%"><br><sub><b>CLAHE before / after</b></sub></td>
<td align="center"><img src="Deep-DS-Multimodal-Down-Syndrome-Screening/Deep-DS-Multimodal-Down-Syndrome-Screening/figures/03_clinical_features_healthy_vs_synthetic_ds.png" width="100%"><br><sub><b>Clinical features: healthy vs synthetic DS</b></sub></td>
</tr>
</table>

<a id="caveats"></a>

## ⚠️ Read this before using the numbers

> [!IMPORTANT]
> 1. **The clinical DS class is synthetic.** Every record in `ObjectDetection.xlsx` is Healthy. The "DS" rows are copies of healthy rows rescaled by literature-based factors (e.g. NT × 1.30–1.55, IT × 0.65–0.85, CM × 1.20–1.50) plus noise. The clinical-only score (AUC ≈ 0.999) therefore measures how well a model recovers these rules, **not** real Down syndrome biology, and SHAP rankings on this branch reflect the generator.
> 2. **Pseudo-pairs, not patients.** Face, ultrasound and clinical samples come from unrelated sources and are matched only by class label.
> 3. **The fused model does not beat its best single branch** in either the paper (Table 12) or the notebook ablation.
> 4. **Two result versions exist** (paper v1 and notebook v2); they are reported separately below.
>
> Full evidence and suggested fixes: [`docs/DATA_AND_VALIDITY_NOTES.md`](Deep-DS-Multimodal-Down-Syndrome-Screening/Deep-DS-Multimodal-Down-Syndrome-Screening/docs/DATA_AND_VALIDITY_NOTES.md).

<a id="results"></a>

## 📊 Results

### Independent test set (243 pseudo-pairs · 73 DS · 170 Healthy)

| | Accuracy | F1 (DS) | AUC-ROC | Sensitivity | Specificity |
|---|:--:|:--:|:--:|:--:|:--:|
| **Paper (v1 run)** | 0.8683 | 0.7808 | 0.9253 | 0.7808 | 0.9059 |
| **Notebook (v2 run)** | **0.9753** | **0.9589** | **0.9927** | 0.9589 | 0.9824 |

v2 confusion matrix: 167 TN · 3 FP · 3 FN · 70 TP. Weights restored from epoch 15 (v2) vs epoch 1 (v1).

<table>
<tr>
<td align="center"><img src="Deep-DS-Multimodal-Down-Syndrome-Screening/Deep-DS-Multimodal-Down-Syndrome-Screening/figures/10_test_set_evaluation_v2.png" width="100%"><br><sub><b>Test-set evaluation (v2)</b></sub></td>
<td align="center"><img src="Deep-DS-Multimodal-Down-Syndrome-Screening/Deep-DS-Multimodal-Down-Syndrome-Screening/figures/09_training_history_v2.png" width="100%"><br><sub><b>Training history (v2)</b></sub></td>
</tr>
</table>

### Five-fold stratified cross-validation (1,618 samples · 487 DS)

| | Accuracy | F1 | AUC | Sensitivity | Specificity |
|---|:--:|:--:|:--:|:--:|:--:|
| Paper (v1) | 96.05% | 0.9338 | 0.9929 ± 0.0036 | 0.9261 | 0.9752 |
| Notebook (v2) | 97.09% ± 1.59 | 0.9499 ± 0.0281 | 0.9961 ± 0.0031 | 0.9241 | 0.9912 |

<details open>
<summary><b>🧪 Ablation (notebook v2)</b> — the clinical-only branch scores highest</summary>
<br>

| Configuration | Accuracy | F1 | AUC |
|---|:--:|:--:|:--:|
| Face only | 0.9218 | 0.8758 | 0.9738 |
| Ultrasound only | 0.9342 | 0.8873 | 0.9792 |
| **Clinical only** *(synthetic DS class)* | 0.9824 | 0.9826 | **0.9991** |
| No Transformer (plain VGG-16 GAP) | 0.9259 | 0.8902 | 0.9898 |
| No Capsule (dense fusion) | 0.9506 | 0.9211 | 0.9873 |
| Full model | 0.9753 | 0.9589 | 0.9927 |

<p align="center"><img src="Deep-DS-Multimodal-Down-Syndrome-Screening/Deep-DS-Multimodal-Down-Syndrome-Screening/figures/17_ablation_component_contribution.png" width="62%"></p>
</details>

<details>
<summary><b>🎚️ Threshold optimisation (v2)</b></summary>
<br>

| Threshold | Accuracy | F1 | Sensitivity | Specificity |
|---|:--:|:--:|:--:|:--:|
| Default 0.50 | 0.9753 | 0.9589 | 0.9589 | 0.9824 |
| Validation-optimal 0.4431 | 0.9465 | 0.9172 | 0.9863 | 0.9294 |

Lowering the threshold trades specificity for sensitivity (3 → 1 missed DS cases, 3 → 12 false alarms).

<p align="center"><img src="Deep-DS-Multimodal-Down-Syndrome-Screening/Deep-DS-Multimodal-Down-Syndrome-Screening/figures/11_threshold_optimisation_v2.png" width="62%"></p>
</details>

<details>
<summary><b>🔁 Cross-validation figure (v2)</b></summary>
<p align="center"><img src="Deep-DS-Multimodal-Down-Syndrome-Screening/Deep-DS-Multimodal-Down-Syndrome-Screening/figures/18_five_fold_cv.png" width="85%"></p>
</details>

<a id="xai"></a>

## 🔍 Explainability

| Method | Modality | What was run | Status in the supplied files |
|---|---|---|---|
| **SHAP** | Clinical (36 features) | mean \|SHAP\| bar + beeswarm | ✅ figures; rankings reflect the synthetic class construction |
| **LIME** | Face | superpixel explanations on example images | ✅ example figure only |
| **Grad-CAM** | Ultrasound (VGG-16 `block5_conv3`) | heatmap + overlay on 4 test scans | ⚠️ heatmap row is blank in the supplied figure |

<table>
<tr>
<td align="center"><img src="Deep-DS-Multimodal-Down-Syndrome-Screening/Deep-DS-Multimodal-Down-Syndrome-Screening/figures/13_shap_mean_abs.png" width="100%"><br><sub><b>SHAP: mean |value|</b></sub></td>
<td align="center"><img src="Deep-DS-Multimodal-Down-Syndrome-Screening/Deep-DS-Multimodal-Down-Syndrome-Screening/figures/16_lime_face_explanations.png" width="100%"><br><sub><b>LIME: face regions</b></sub></td>
<td align="center"><img src="Deep-DS-Multimodal-Down-Syndrome-Screening/Deep-DS-Multimodal-Down-Syndrome-Screening/figures/12_gradcam_ultrasound.png" width="100%"><br><sub><b>Grad-CAM (blank heatmaps)</b></sub></td>
</tr>
</table>

<a id="evidence"></a>

## 🔬 Claims vs evidence

| Claim in the paper | Evidence in this repo |
|---|---|
| Test AUC 0.9253, CV AUC 0.9929 ± 0.0036 | ⚠️ paper-only (v1); latest notebook run gives 0.9927 / 0.9961 ± 0.0031 |
| Multimodal fusion beats every single branch (DeLong *p* < 0.05) | ❌ contradicted by paper Table 12 and by the notebook ablation; **no DeLong code** |
| 95% bootstrap CI [0.9104, 0.9402] | ❓ no supporting code or output |
| Grad-CAM localises NT / nasal bone with 85.7% accuracy | ❓ no code (no expert annotations, no IoU) · ⚠️ figure shows blank maps |
| LIME consistent on 87% of DS images | ❓ no supporting code or output |
| SHAP: thalami_height, it_height most discriminative | ⚠️ depends on the run; v2 figures rank other features, and the class is synthetic |
| Clinical DS data come from annotations + SMOTE | ❌ notebook builds the DS class synthetically |

<a id="structure"></a>

## 🗂️ Repository structure

```text
Deep-DS-Multimodal-Down-Syndrome-Screening/
└── Deep-DS-Multimodal-Down-Syndrome-Screening/
    ├── 📄 paper/        final paper (PDF; v1 run)
    ├── 📓 notebook/     Kaggle pipeline (v2): preprocessing, model, XAI, ablation, CV
    ├── 🧾 logs/         run output (v2) and revised-code listing
    ├── 🖼️ figures/      20 figures from the runs (renamed in reading order)
    ├── 🧾 docs/         data provenance and validity notes
    ├── 🎨 assets/       banner and local badges
    ├── 📦 requirements.txt
    └── ⚖️ LICENSE
```

<a id="reproduce"></a>

## 🔁 Reproduce

1. Open `Deep-DS-Multimodal-Down-Syndrome-Screening/Deep-DS-Multimodal-Down-Syndrome-Screening/notebook/deep_ds_pipeline_v2.ipynb` on Kaggle (2 × Tesla T4, TensorFlow 2.19).
2. Attach the three Kaggle datasets referenced in the notebook (merged face images, fetal-ultrasound dataset, `ObjectDetection.xlsx`); **datasets are not redistributed here**.
3. Run top to bottom. Key settings: Nadam, learning rate 5×10⁻⁵, batch 64, up to 70 epochs, early stopping on `val_auc` (patience 5), seed fixed in the notebook.

<details>
<summary><b>⚙️ Hyper-parameters (paper v1)</b></summary>
<br>

| Setting | Value |
|---|---|
| Optimiser / LR | Nadam / 5×10⁻⁵ |
| Batch / epochs | 64 / 70 (early stopping, patience 5) |
| Input | 224 × 224 × 3, ImageNet VGG-16, 80% of base layers frozen |
| Fusion | concatenation → Dropout 0.25 → capsule layer (16 × 16) |
| Class weights | US: Healthy 0.703, DS 1.727 · multimodal: Healthy 0.7155, DS 1.6598 |

</details>

<a id="roadmap"></a>

## 🗺️ Roadmap

- [x] Three-branch model, XAI hooks, ablation and 5-fold CV in one notebook
- [ ] Replace the synthetic clinical DS class with real measurements, or label the branch as a simulation
- [ ] Generate any synthetic data after splitting; keep paired copies within one split
- [ ] Use patient-level paired data, or switch to decision-level fusion and drop multimodal-benefit claims
- [ ] Fix and re-run Grad-CAM; add the localisation, DeLong and bootstrap analyses, or remove the claims
- [ ] Align paper, figures and logs to one run; multi-seed evaluation and an external test set
- [ ] Check source/scanner leakage in the face and ultrasound datasets

## 🧑‍⚕️ Ethics

Deep-DS is a research prototype. Any real use would need prospective validation, regulatory clearance and clinician oversight, and positive results must be confirmed by cytogenetic testing. The figures include publicly available face photographs of children; remove them if you do not have the right to redistribute them.

## ⚖️ License

Code and documentation: [MIT](Deep-DS-Multimodal-Down-Syndrome-Screening/Deep-DS-Multimodal-Down-Syndrome-Screening/LICENSE). Datasets and pretrained weights have their own terms.

<div align="center"><br>⭐ <i>If you find this useful, consider starring the repository.</i> ⭐</div>
