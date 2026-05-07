# Image Classification with Machine Learning

A Python project comparing multiple machine learning classifiers for image classification across natural scene categories (forest, mountain, music).

## Overview

Images are preprocessed into grayscale 32×32 feature vectors, normalized, and fed into three classifiers for performance comparison.

## Models Compared

- **Decision Tree**
- **Gaussian Naive Bayes**
- **MLP Neural Network** (Multi-Layer Perceptron)

## Features

- Image loading and preprocessing with `scikit-image`
- Feature scaling with `StandardScaler`
- Evaluation using accuracy, F1-score, and confusion matrices
- Side-by-side confusion matrix visualizations via Seaborn

## Requirements

```
numpy
matplotlib
seaborn
scikit-image
scikit-learn
```

Install with:
```bash
pip install numpy matplotlib seaborn scikit-image scikit-learn
```

## Dataset

The dataset contains three image categories: `forest`, `mountain`, and `music`.  
Download link: https://drive.google.com/file/d/1tuE-Bv0M4S2ZXln3nqhBXruhpApAp5Ru/view?usp=share_link

Place images in the following structure:
```
data/
├── forest/
├── mountain/
└── music/
```

Then update the `input_dir` path in `main.py` accordingly.

## Usage

```bash
python main.py
```

## Report

See `report.pdf` for full methodology, experiments, and results.
