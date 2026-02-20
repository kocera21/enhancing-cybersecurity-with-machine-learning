# Enhancing Cyber Security with Machine Learning

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://python.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-orange.svg)](https://scikit-learn.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> A machine learning approach to detecting and classifying cyber-attacks using the **NSL-KDD** dataset and **Random Forest** algorithm.

**Authors:** D. Taysı & A. B. Koçer — Istanbul Technical University

---

## Overview

This project demonstrates how machine learning can enhance cybersecurity by automatically detecting various types of network intrusions. Using the NSL-KDD dataset (an improved version of KDD'99), we train Random Forest classifiers to identify four major categories of cyber-attacks:

| Attack Type | Description |
|-------------|-------------|
| **DoS** (Denial of Service) | Overwhelms server resources with malicious requests |
| **Probe** | Scans a network to gather information about vulnerabilities |
| **R2L** (Remote-to-Local) | Unauthorized access from a remote machine |
| **U2R** (User-to-Root) | Escalation from normal user to root/admin privileges |

## Results

The Random Forest algorithm achieves excellent detection accuracy:

| Attack Type | Accuracy | Precision | Recall | F1 Score |
|-------------|----------|-----------|--------|----------|
| DoS         | ~99.5%   | High      | High   | High     |
| Probe       | ~96.4%   | High      | High   | High     |
| U2R         | ~88.4%   | Moderate  | Moderate | Moderate |
| R2L         | ~72.3%   | Moderate  | Lower  | Lower    |

> R2L attacks are hardest to detect because their traffic patterns closely resemble normal user behavior.

## Project Structure

```
├── main.py                  # Entry point — runs the full pipeline
├── src/
│   ├── __init__.py
│   ├── data_loader.py       # Dataset download, loading & preprocessing
│   ├── classifier.py        # Random Forest training & evaluation
│   └── visualizer.py        # Charts, confusion matrices, PMF analysis
├── data/                    # NSL-KDD dataset (auto-downloaded)
├── results/
│   ├── evaluation_results.json
│   ├── figures/             # Generated plots
│   └── models/              # Saved Random Forest models (.joblib)
├── docs/
│   ├── Project-final.pdf    # Full research paper
│   └── Project-final.docx
├── requirements.txt
├── LICENSE
└── README.md
```

## Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/enhancing-cybersecurity-ml.git
cd enhancing-cybersecurity-ml
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the pipeline
```bash
python main.py
```

The script will automatically:
1. Download the NSL-KDD dataset (if not present)
2. Preprocess and encode features
3. Train Random Forest classifiers for each attack type
4. Print confusion matrices and accuracy scores
5. Save models and generate visualization plots in `results/`

## Methodology

```
NSL-KDD Dataset
      │
      ▼
┌─────────────┐
│  Data Loading │──► Load train/test CSV files
│  & Cleaning   │──► Map attack labels to categories
└──────┬────────┘
       │
       ▼
┌──────────────┐
│  Feature      │──► Label-encode categorical features
│  Engineering  │──► Binary labeling per attack type
└──────┬────────┘
       │
       ▼
┌──────────────┐
│  Random Forest│──► Train one classifier per attack
│  Training     │──► 100 decision trees, parallel
└──────┬────────┘
       │
       ▼
┌──────────────┐
│  Evaluation   │──► Confusion matrix, accuracy, F1
│  & Reporting  │──► PMF analysis & visualizations
└──────────────┘
```

## Visualizations Generated

- **Attack Distribution** — Bar chart showing the count of each attack type in the dataset
- **Confusion Matrices** — Heatmap for each attack type showing TP, TN, FP, FN
- **Accuracy Comparison** — Side-by-side accuracy bars for all attack types
- **PMF Analysis** — Probability Mass Function with E[X], Variance, and Standard Deviation
- **Feature Importance** — Top features contributing to each attack detection

## Dataset

The **NSL-KDD** dataset is automatically downloaded when you run the pipeline. It contains:
- **125,973** training records
- **22,544** test records
- **41** features per record
- Attack labels mapped to 4 categories + Normal

Reference: R. Thomas and D. Pavithran, *"A Survey of Intrusion Detection Models based on NSL-KDD Data Set,"* 2018 Fifth HCT Information Technology Trends (ITT).

## Technologies Used

- **Python 3.8+**
- **scikit-learn** — Random Forest, metrics, preprocessing
- **pandas** — Data manipulation
- **NumPy** — Numerical computation
- **matplotlib & seaborn** — Visualization
- **joblib** — Model persistence

## References

1. D. Kumar and K. P. Kumar, *"Artificial Intelligence based Cyber Security Threats Identification,"* INOCON 2023.
2. S. Kumar, B. P. Singh and V. Kumar, *"A Semantic Machine Learning Algorithm for Cyber Threat Detection,"* ICAC3N 2021.
3. R.-F. Hong, S.-C. Horng and S.-S. Lin, *"Machine Learning in Cyber Security Analytics using NSL-KDD Dataset,"* TAAI 2021.
4. P. Sornsuwit and S. Jaiyen, *"Intrusion Detection Model based on Ensemble Learning for U2R and R2L Attacks,"* ICITEE 2015.

> See the full reference list in [docs/Project-final.pdf](docs/Project-final.pdf).

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

## Contributing

Contributions are welcome! Feel free to open issues or submit pull requests for:
- Adding new ML algorithms (XGBoost, SVM, Deep Learning)
- Improving feature engineering
- Extending to other datasets (CICIDS, UNSW-NB15)
