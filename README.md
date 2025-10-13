# SepsisBERT: Temporal Causal Attention for Early Sepsis Detection

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org)

> **Early sepsis prediction using novel Temporal Causal Attention transformers**

## 🚀 Overview

SepsisBERT is a transformer-based model designed for early sepsis detection in ICU patients. Our novel **Temporal Causal Attention (TCA)** mechanism enforces strict temporal causality while incorporating learnable decay functions to weight recent observations more heavily.

### Key Features
- ⚡ **Real-time Prediction**: Strict causal masking for clinical deployment
- 🕐 **Temporal Awareness**: Learnable decay functions for time-dependent importance
- 🔍 **Multi-scale Analysis**: Simultaneous short-term and long-term pattern recognition
- 📊 **Interpretable**: Attention visualization and feature importance analysis

## 📋 Results

| Model | AUROC | AUPRC | Early Warning (hours) |
|-------|-------|-------|---------------------|
| Logistic Regression | 0.72 ± 0.03 | 0.35 ± 0.04 | 2.1 |
| LSTM | 0.81 ± 0.02 | 0.48 ± 0.03 | 5.2 |
| **SepsisBERT (Ours)** | **0.87 ± 0.01** | **0.61 ± 0.02** | **7.3** |

*Results on MIMIC-IV test set*

## 🏗️ Architecture

![Architecture Diagram](docs/images/architecture.png)

## 🛠️ Installation

```bash
git clone https://github.com/yourusername/SepsisBERT-Early-Detection.git
cd SepsisBERT-Early-Detection

# Create environment
conda env create -f environment.yml
conda activate sepsisbert

# Install package
pip install -e .
