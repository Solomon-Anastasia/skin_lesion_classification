# Multi-class Skin Lesion Classification from Dermoscopic Images

Transfer learning with **EfficientNet-B0** on **HAM10000**, with **Grad-CAM** interpretability and an interactive **Gradio** demo.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1i-B73tgPYvTZklbnHcKmGBDOAcnhh6N8)
![Python](https://img.shields.io/badge/Python-3.10+-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-EfficientNet--B0-ee4c2c)
![License](https://img.shields.io/badge/Use-Research%20%26%20Education-lightgrey)

> **Disclaimer:** This is a research and educational project. It is **not** a medical device and must **not** be used for clinical diagnosis.

---

## Overview

Early detection of melanoma substantially improves patient survival, yet visually distinguishing malignant from benign pigmented lesions is difficult even for trained clinicians. This project trains a convolutional neural network to classify dermoscopic images into **seven diagnostic categories** using the HAM10000 dataset (10,015 images).

The pipeline deliberately addresses three issues that are common in medical imaging and often overlooked:

1. **Data leakage**: HAM10000 contains several images of the same lesion, so the data is split at the *lesion* level (`lesion_id`), not the image level.
2. **Severe class imbalance**: roughly 58:1 between the largest (`nv`) and smallest (`df`) class, handled with a class-weighted loss and imbalance-aware model selection.
3. **Interpretability**: Grad-CAM heatmaps check that the model looks at the lesion rather than artefacts such as rulers, hair or ink marks.

## Diagnostic categories

| Code | Diagnosis | Clinical nature |
|---|---|---|
| `akiec` | Actinic keratosis / intraepithelial carcinoma (Bowen's disease) | Pre-malignant / malignant |
| `bcc` | Basal cell carcinoma | Malignant |
| `bkl` | Benign keratosis-like lesions | Benign |
| `df` | Dermatofibroma | Benign |
| `mel` | Melanoma | Malignant |
| `nv` | Melanocytic nevi | Benign |
| `vasc` | Vascular lesions | Benign |

## Pipeline

| Stage | Method |
|---|---|
| Data partitioning | Stratified group split by `lesion_id` (~72% train / 14% val / 14% test) |
| Model | EfficientNet-B0, ImageNet initialisation, full fine-tuning, dropout (0.3) + 7-way linear head |
| Optimisation | AdamW, one-cycle LR schedule, mixed precision, early stopping |
| Imbalance handling | Inverse-frequency class weights, label smoothing (0.1), balanced-accuracy model selection |
| Augmentation | Random resized crop, horizontal/vertical flips, rotation, colour jitter |
| Evaluation | Balanced accuracy, macro F1, one-vs-rest ROC-AUC, confusion matrix, test-time augmentation |
| Interpretability | Grad-CAM on the final convolutional block |
| Deployment | Gradio web interface |

## Key design decisions

- **Lesion-level splitting.** `StratifiedGroupKFold` grouped by `lesion_id` guarantees that no lesion appears in more than one partition (verified with assertions in the code). An image-level split would place near-duplicate images in both train and test sets and inflate the reported performance.
- **Balanced accuracy for model selection.** Plain accuracy is misleading here: a classifier that always predicts `nv` already reaches about 67%. The checkpoint with the best validation balanced accuracy is kept.
- **Clinically motivated metrics.** In addition to the seven-class metrics, the evaluation reports melanoma-vs-rest and malignant-vs-benign sensitivity, specificity and ROC-AUC, since a missed melanoma is far costlier than a false alarm.
- **Test set used once.** The held-out test set is only evaluated after model selection is finished.

## Getting started

### Run on Google Colab (recommended)

1. Click the **Open in Colab** badge above.
2. Select `Runtime > Change runtime type > T4 GPU`.
3. Select `Runtime > Run all`.

Expected runtime: approximately **20 to 30 minutes** on a T4 GPU.

### Run locally

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>

pip install torch torchvision numpy pandas matplotlib seaborn scikit-learn pillow kagglehub gradio
python skin_lesion_classification_ham10000.py
```

A CUDA-capable GPU is strongly recommended; the script falls back to CPU, but training will be slow.

> The script was exported from a Colab notebook. Lines beginning with `!` (shell commands such as `!pip install`) and the optional `google.colab` imports only work in Colab or Jupyter. Remove or replace them when running as a plain Python script, or use the notebook version.

### Dataset

The data is downloaded automatically from Kaggle with [`kagglehub`](https://github.com/Kaggle/kagglehub):

- Dataset: [`kmader/skin-cancer-mnist-ham10000`](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000)

Public datasets can normally be downloaded without authentication. If credentials are requested, create an API token at kaggle.com (Settings > API) and set `KAGGLE_USERNAME` and `KAGGLE_KEY` (as Colab Secrets in Colab, or as environment variables locally).

## Configuration

Main hyperparameters (defined at the top of the script):

| Parameter | Value |
|---|---|
| Image size | 224 x 224 |
| Batch size | 32 |
| Epochs | 15 (early stopping, patience 5) |
| Learning rate | 3e-4 (one-cycle) |
| Weight decay | 1e-4 |
| Seed | 42 |

## Outputs

- `best_model.pth`: best checkpoint by validation balanced accuracy
- `skin_lesion_efficientnet_b0.pth`: final export containing the weights, class names, image size and headline test metrics
- Plots: class distribution, augmented samples, training curves, confusion matrices, ROC curves, Grad-CAM examples
- A public `gradio.live` link for the interactive demo

## Results

<!-- Fill in after running the notebook on your final split. -->

| Metric | Test value |
|---|---|
| Accuracy | _TBD_ |
| Balanced accuracy | _TBD_ |
| Macro F1 | _TBD_ |
| Macro ROC-AUC (OvR) | _TBD_ |
| Melanoma sensitivity | _TBD_ |
| Melanoma specificity | _TBD_ |
| Melanoma ROC-AUC | _TBD_ |
| Malignant-vs-benign ROC-AUC | _TBD_ |

You can also add screenshots of the confusion matrix and Grad-CAM figures here, for example:

```markdown
![Confusion matrix](images/confusion_matrix.png)
![Grad-CAM examples](images/gradcam.png)
```

## Demo

After running the final cell, open the generated `gradio.live` link, upload a dermoscopic image, and the app returns the top class probabilities together with the Grad-CAM heatmap.

## Limitations

- HAM10000 comes from a small number of centres and mostly represents lighter skin types, which limits generalisation to other populations and imaging devices.
- Ground truth for part of the dataset is based on expert consensus or follow-up rather than histopathology.
- Results come from a single train/validation/test split, so no confidence intervals are estimated.

## Future work

- Higher-capacity backbones (EfficientNet-B3, ConvNeXt) and higher input resolution (300 to 380 px)
- Five-fold cross-validation with ensembling, and bootstrap confidence intervals
- Multimodal fusion of image features with patient metadata (age, sex, anatomical site)
- Operating-point calibration for melanoma to reach a target sensitivity
- External validation on ISIC 2019 and ISIC 2020

## References

1. Tschandl, P., Rosendahl, C., and Kittler, H. (2018). The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions. *Scientific Data*, 5, 180161.
2. Tan, M., and Le, Q. V. (2019). EfficientNet: Rethinking model scaling for convolutional neural networks. *ICML*.
3. Selvaraju, R. R., et al. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. *ICCV*.

## License

Released for research and educational purposes. Add a license file (e.g. MIT) before publishing, and note that the HAM10000 dataset has its own license terms (CC BY-NC 4.0).
