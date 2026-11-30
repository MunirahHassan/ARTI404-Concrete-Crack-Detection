# Concrete Crack Detection Using Image Processing (ARTI 403)

**Course:** ARTI 403 — Digital Image Processing  

### Team Members
* Heba Khaled Askar
* Fatimah Emad Alarfaj
* Jawaher Shaya Hazazi
* Ghaida Hashem Alqarni
* Munirah Hassan Albuainain


---

## Project Overview
Manual inspection of concrete surfaces is slow, subjective, and difficult to scale. This project investigates **whether classical image preprocessing improves the classification performance of a lightweight, handcrafted-feature Linear SVM classifier**, and compares contrast enhancement against noise suppression under a controlled experimental setup.

## Dataset
* **Source:** [Concrete Crack Images for Classification — Mendeley Data (Version 2)](https://data.mendeley.com/datasets/5y9wdsg2zt/2)
* **Size & Balance:** 40,000 RGB JPEG images (`227 × 227` pixels) — 20,000 cracked (`Positive`) and 20,000 non-cracked (`Negative`).
* **Data Split:** Stratified 70% / 15% / 15% split (`28,000` train / `6,000` validation / `6,000` test) with `random_state = 42`.

## Methodology
1. **Base Pipeline:** Grayscale conversion and resizing to `64 × 64` pixels.
2. **Preprocessing Configurations Evaluated:**
   * **Baseline:** Grayscale + resize only
   * **CLAHE:** Contrast Limited Adaptive Histogram Equalization (`clipLimit = 2.0`, `8 × 8` tile grid)
   * **Gaussian Blur:** `3 × 3` Gaussian filter ($\sigma \approx 0.8$)
   * **CLAHE + Gaussian Blur:** Contrast enhancement followed by Gaussian smoothing
3. **Feature Extraction (`1,774` features per image):**
   * **HOG:** `9` orientation bins, `8 × 8` pixels/cell, `2 × 2` cells/block, `L2-Hys` normalization (`1,764` features)
   * **Uniform LBP:** `P = 8` neighbors, `R = 1` radius, normalized 10-bin histogram (`10` features)
4. **Classifier:** `StandardScaler` + `LinearSVC` (`C = 1.0`, `dual = False`, `max_iter = 3000`, `random_state = 42`) inside a `scikit-learn` Pipeline.

## Summary of Results

### Validation Set (6,000 Images)
| Configuration | Accuracy (%) | Precision (%) | Recall (%) | F1-Score (%) | Training Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline (grayscale + resize) | 97.33 | 97.75 | 96.90 | 97.32 | 25.3 |
| CLAHE | 94.03 | 94.75 | 93.23 | 93.99 | 38.2 |
| **Gaussian Blur (Selected)** | **98.33** | **98.72** | **97.93** | **98.33** | **14.1** |
| CLAHE + Gaussian Blur | 95.30 | 95.76 | 94.80 | 95.28 | 32.0 |

### Held-Out Test Set (6,000 Images)
* **Accuracy:** `98.47%` (+0.65 pp over Baseline)
* **Precision:** `98.66%`
* **Recall (Cracked):** `98.27%` (+0.90 pp; missed cracks reduced from 79 to 52)
* **F1-Score:** `98.46%`
* **Confusion Matrix:** `TN = 2,960`, `FP = 40`, `FN = 52`, `TP = 2,948` (92 total errors / `1.53%` error rate)

## Repository Contents
* `ARTI404_Concrete_Crack_Detection.ipynb`: Complete Google Colab / Jupyter notebook containing dataset integrity checks, stratified splitting, preprocessing comparisons, feature extraction, SVM training, and error analysis.

## Requirements
```bash
pip install numpy pandas opencv-python scikit-image scikit-learn matplotlib tqdm
