# Calibration & Out-of-Distribution (OOD) Detection Benchmark for Vision Models

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An empirical benchmark evaluating **Standard Cross-Entropy**, **Post-hoc Temperature Scaling**, **Monte Carlo (MC) Dropout**, and **Label Smoothing** on predictive calibration (**ECE, NLL, Brier Score**), **Out-of-Distribution (OOD) detection (AUROC)**, and inference latency using **ResNet-18** on **CIFAR-10 (ID)** vs. **SVHN (OOD)**.

> **Headline Finding:** **Post-hoc Temperature Scaling ($T=1.25$)** cut Expected Calibration Error (ECE) by **53.5%** (`1.55%` $\rightarrow$ `0.72%`), improved OOD AUROC to **96.45%**, and preserved **95.46%** accuracy with **zero inference latency overhead**—outperforming 20-pass MC Dropout (`3.8×` slower) on every uncertainty metric.

---

## 1. Motivation

High classification accuracy does not guarantee a trustworthy model. Deep neural networks frequently produce miscalibrated probabilities and overconfident predictions on out-of-distribution inputs. This repository benchmarks four widely used calibration and uncertainty estimation techniques under a strictly controlled protocol on a single NVIDIA Tesla T4 GPU.

---

## 2. Experimental Setup

| Component | Configuration |
| :--- | :--- |
| **Backbone** | Pretrained `ResNet-18` with `Dropout(p=0.2)` classification head |
| **In-Distribution (ID)** | `CIFAR-10` (45k train / 5k validation for Temperature Scaling / 10k test) |
| **Out-of-Distribution (OOD)** | `SVHN` test split (10,000 samples) |
| **Training Protocol** | 4 epochs, `AdamW` (`lr=3e-4`, weight decay `1e-4`), Cosine LR, `128×128` resolution, AMP |
| **Methods Compared** | Standard CE, Temperature Scaling (`L-BFGS` on val NLL), MC Dropout (`T=20`), Label Smoothing ($\epsilon=0.1$) |
| **OOD Score** | Predictive Entropy $H(p) = -\sum_c p_c \log p_c$ |
| **Hardware** | Single NVIDIA Tesla T4 GPU |

---

## 3. Results

![Calibration and OOD Results](assets/calibration_ood_results.png)

| Method | Accuracy (%) | ECE (%) $\downarrow$ | NLL $\downarrow$ | Brier Score $\downarrow$ | OOD AUROC (%) $\uparrow$ | Eval Time (sec) $\downarrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline (Standard CE) | 95.46 | 1.55 | 0.1501 | 0.0715 | 95.66 | **8.32** |
| **Temperature Scaling (T=1.25)** | 95.46 | **0.72** | **0.1426** | **0.0704** | **96.45** | **8.32** |
| MC Dropout (T=20) | 95.40 | 1.42 | 0.1491 | 0.0714 | 95.69 | 31.47 |
| Label Smoothing ($\epsilon=0.1$) | **95.65** | 8.48 | 0.2156 | 0.0755 | **96.45** | 8.81 |

---

## 4. Key Takeaways

1. **Temperature Scaling Dominates the Pareto Frontier:** Optimizing a single scalar temperature ($T=1.25$) on a held-out validation set halved ECE (`1.55%` $\rightarrow$ `0.72%`), achieved the lowest NLL (`0.1426`) and Brier Score (`0.0704`), and tied for the highest OOD AUROC (**96.45%**) at zero runtime cost.
2. **Label Smoothing's Underconfidence Trade-off:** While Label Smoothing ($\epsilon=0.1$) achieved the highest accuracy (**95.65%**) and strong OOD separation (**96.45% AUROC**), it systematically suppressed predicted confidences—causing severe undercalibration (**8.48% ECE**), clearly visible above the diagonal in the reliability diagram.
3. **MC Dropout Compute Cost vs. Gain:** Running 20 stochastic forward passes increased inference time by **3.8×** (`8.32s` $\rightarrow$ `31.47s`) while yielding only marginal gains over the uncalibrated baseline (`1.42%` vs. `1.55%` ECE) and trailing Temperature Scaling across all uncertainty metrics.

---

## 5. Reproducibility

1. Open `notebooks/vision_calibration_ood_bench.ipynb` in Google Colab.
2. Select **Runtime -> Change runtime type -> T4 GPU**.
3. Run all cells sequentially (~12–15 minutes total runtime). All metrics, reliability bins, and plots are saved automatically.
