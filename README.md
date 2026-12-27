# 🎗️ Multimodal Fusion of Text-Image Classification for Breast Cancer

## 📌 Overview
This project implements a multimodal deep learning approach that fuses **text data** and **medical images** for breast cancer classification. By combining both modalities, the model achieves better diagnostic accuracy than single-modality approaches.
## Overview
Benign vs malignant classification of BreakHis histology images
using EfficientNet-B4. Learning project, not for medical use.

## How to run
python train_image_only.py  (GPU recommended)

## Correction
An earlier version reported 100% accuracy. Its text input was
generated from the labels (data leakage), so that result was invalid.
The older multimodal files are kept only for reference.

## Results
Patient-wise split (57 train / 11 val / 13 test patients), image-only.
Test set: 1,288 images.
Accuracy 79.4% | Malignant recall 83.6% | Benign recall 70.8%
F1 (malignant) 0.845 | ROC-AUC 0.870
Limitation: few test patients; one split only.

## 🛠️ Technologies Used
- Python
- PyTorch
- Torchvision
- Transformers (HuggingFace)
- Gradio
- Pillow
- NumPy

## 👩‍💻 Author
**Manya** — [GitHub Profile](https://github.com/Manya1892005)

## 📄 License
This project is open-source under the [MIT License](LICENSE).
## 📥 Model Weights
  Download the trained model from [Google Drive ](https://drive.google.com/file/d/1-dPQQjhZsoakef9ZLkaBBa1yCHNJ_iT3/view?usp=drive_link)
