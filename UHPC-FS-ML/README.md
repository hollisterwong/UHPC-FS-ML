# UHPC Flexural Strength Prediction

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)
![Status](https://img.shields.io/badge/Status-Under%20Review-orange.svg)

A machine learning framework for predicting the flexural strength of Ultra-High Performance Concrete (UHPC) using ensemble learning methods with comprehensive interpretability analysis.

---

## Background

Ultra-High Performance Concrete (UHPC) is a next-generation cementitious composite material characterized by exceptional mechanical properties, including compressive strength exceeding 150 MPa, tensile strength surpassing 8 MPa, and superior durability. The flexural strength of UHPC is a critical design parameter for structural applications such as bridge deck connections, seismic retrofitting, and thin-shell architectural elements.

However, predicting UHPC flexural strength remains challenging due to:

- Complex interactions among 17+ mixture design parameters
- Nonlinear relationships between fiber reinforcement and matrix properties
- Synergistic effects of multiple supplementary cementitious materials
- Time-dependent hydration kinetics

This framework addresses these challenges through systematic machine learning benchmarking and domain-informed feature engineering.

---

## Highlights

| Feature | Description |
|---------|-------------|
| **20 ML Algorithms** | Comprehensive benchmarking across 7 methodological categories |
| **Statistical Rigor** | 30 repeated experiments with frequentist and Bayesian validation |
| **External Validation** | Independent dataset (n=333) for generalization assessment |
| **Uncertainty Quantification** | 6 complementary methods achieving <6% prediction uncertainty |
| **Multi-method Interpretability** | SHAP, ALE, PDP+ICE, and LIME analysis |
| **Practical Tool** | User-friendly GUI for real-time prediction |

---

## Model Performance

### Internal Validation (5-Fold CV × 30 Runs)

| Model | R² | RMSE (MPa) | MAE (MPa) | MAPE (%) |
|-------|-----|------------|-----------|----------|
| **CatBoost** | **0.885 ± 0.039** | **3.27 ± 0.59** | **2.16 ± 0.38** | **8.52 ± 1.47** |
| StackingRegressor | 0.868 ± 0.028 | 3.52 ± 0.43 | 2.29 ± 0.30 | 9.03 ± 1.21 |
| GradientBoosting | 0.867 ± 0.035 | 3.53 ± 0.52 | 2.33 ± 0.35 | 9.11 ± 1.38 |
| XGBoost | 0.864 ± 0.027 | 3.57 ± 0.43 | 2.35 ± 0.31 | 9.24 ± 1.24 |
| LightGBM | 0.834 ± 0.055 | 3.94 ± 0.67 | 2.58 ± 0.47 | 10.21 ± 1.82 |

### External Validation (Independent Dataset)

| Metric | Dataset A (n=321) | Dataset B (n=333) | Combined |
|--------|-------------------|-------------------|----------|
| R² | 0.852 | 0.814 | 0.849 |
| RMSE (MPa) | 3.81 | 3.48 | 3.65 |
| MAE (MPa) | 2.48 | 2.40 | 2.44 |

### Roy's Criteria for External Validation

| Parameter | Value | Criterion | Status |
|-----------|-------|-----------|--------|
| k | 0.983 | 0.85–1.15 | ✓ Pass |
| k' | 1.001 | 0.85–1.15 | ✓ Pass |
| R²₀ | 0.997 | ≈1.0 | ✓ Pass |
| Rₘ | 0.523 | >0.5 | ✓ Pass |

---

## Dataset Description

### Primary Dataset (Dataset A)

- **Samples**: 321 experimental observations
- **Source**: Compiled from peer-reviewed literature
- **Strength Range**: 7.8 – 55.5 MPa
- **Fiber Types**: Steel, Basalt, Glass, Polypropylene

### External Validation Dataset (Dataset B)

- **Samples**: 333 experimental observations
- **Source**: Independent published dataset
- **Strength Range**: Comparable to Dataset A
- **Fiber Types**: Steel fiber only

### Input Parameters (17 Features)

| Category | Parameter | Description | Unit | Range |
|----------|-----------|-------------|------|-------|
| Binder | C | Cement | kg/m³ | 317 – 1120 |
| | SF | Silica Fume | kg/m³ | 0 – 270 |
| | QP | Quartz Powder | kg/m³ | 0 – 255 |
| | FA | Fly Ash | kg/m³ | 0 – 475 |
| | SL | Slag | kg/m³ | 0 – 475 |
| | MK | Metakaolin | kg/m³ | 0 – 56 |
| Aggregate | S | Sand | kg/m³ | 0 – 1503 |
| | QS | Quartz Sand | kg/m³ | 0 – 1170 |
| Liquid | W | Water | kg/m³ | 141 – 234 |
| | SP | Superplasticizer | kg/m³ | 8 – 96 |
| Curing | Age | Curing Age | days | 1 – 360 |
| Fiber | L | Fiber Length | mm | 0 – 20 |
| | D | Fiber Diameter | mm | 0 – 0.86 |
| | BV | Basalt Fiber Vol. | % | 0 – 3 |
| | PPV | Polypropylene Vol. | % | 0 – 3 |
| | GV | Glass Fiber Vol. | % | 0 – 3 |
| | SSV | Steel Fiber Vol. | % | 0 – 8 |

### Engineered Features (8 Features)

| Feature | Formula | Physical Significance |
|---------|---------|----------------------|
| W/C ratio | W / C | Hydration kinetics control |
| Total Binder | C + SF + FA + SL + MK | Cementitious material content |
| W/B ratio | W / Total_Binder | Porosity and strength control |
| SF/C ratio | SF / C | Pozzolanic reaction level |
| Total Fiber | BV + PPV + GV + SSV | Fiber reinforcement content |
| Fiber Aspect Ratio | L / D | Pullout resistance parameter |
| Fiber Reinforcing Index | Total_Fiber × (L/D) | Combined reinforcement effect |
| Steel Efficiency | SSV × L / D | Steel fiber bridging capacity |

---

## Methodology

### Machine Learning Algorithms (20 Models, 7 Categories)

```
├── Gradient Boosting
│   ├── CatBoost
│   ├── XGBoost
│   ├── LightGBM
│   ├── GradientBoosting
│   └── AdaBoost
├── Tree Ensemble
│   ├── RandomForest
│   ├── ExtraTrees
│   ├── Bagging
│   └── DecisionTree
├── Penalized Linear
│   ├── LinearRegression
│   ├── Ridge
│   ├── Lasso
│   ├── ElasticNet
│   ├── BayesianRidge
│   └── SGD
├── Proximity-based
│   └── KNeighbors
├── Kernel-based
│   └── SVR
├── Neural Network
│   └── MLP
└── Meta Ensemble
    ├── VotingRegressor
    └── StackingRegressor
```

### Statistical Validation

- **Frequentist**: Friedman test (χ² = 535.07, p < 0.001) with Nemenyi post-hoc
- **Bayesian**: Bayes Factor analysis (BF₁₀ < 0.01 for 17/19 comparisons)
- **Effect Size**: Cohen's d for practical significance

### Interpretability Methods

| Method | Purpose |
|--------|---------|
| SHAP | Global and local feature importance |
| ALE | Accumulated local effects visualization |
| PDP + ICE | Partial dependence with individual trajectories |
| LIME | Local linear approximation for single predictions |

### Uncertainty Quantification

| Method | Uncertainty (%) | 95% CI Width (MPa) |
|--------|-----------------|-------------------|
| Monte Carlo (n=100) | 5.76 | 5.81 |
| Bootstrap (n=500) | 5.85 | 5.97 |
| Prediction Interval | — | 5.56 |
| Bayesian Credible Interval | — | 6.02 |
| Ensemble Disagreement | 4.04 | 3.20 |
| Conformal Prediction | — | 19.82 |

---

## Repository Structure

```
UHPC-FS-ML/
├── README.md
├── LICENSE
├── requirements.txt
├── data/
│   ├── uhpc_flexural_strength_1.csv      # Primary dataset
│   └── uhpc_flexural_external.csv        # External validation (coming soon)
├── src/
│   ├── catboost_uhpc.py                  # CatBoost prediction model
│   └── gui_flexural.py                   # GUI application
├── results/
│   └── (generated after running)
└── docs/
    └── (coming soon)
```

---

## Installation

### Requirements

- Python 3.10+
- pip package manager

### Setup

```bash
git clone https://github.com/hollisterwong/UHPC-FS-ML.git
cd UHPC-FS-ML
pip install -r requirements.txt
```

### Dependencies

```
numpy>=1.21.0
pandas>=1.3.0
scikit-learn>=1.0.0
catboost>=1.2.0
scipy>=1.7.0
customtkinter>=5.0.0
```

---

## Usage

### Command Line

```bash
python src/catboost_uhpc.py
```

### GUI Application

```bash
python src/gui_flexural.py
```

### Python API

```python
from catboost_uhpc import UHPCFlexuralPredictor, Config

# Initialize
config = Config(iterations=500, depth=4)
predictor = UHPCFlexuralPredictor(config)

# Train
df = predictor.load_data('data/uhpc_flexural_strength_1.csv')
X_train, X_test, y_train, y_test = predictor.prepare_data(df)
predictor.train(X_train, y_train)

# Evaluate
metrics = predictor.evaluate(X_train, X_test, y_train, y_test)
print(f"Test R²: {metrics['test']['R2']:.4f}")

# Feature importance
importance = predictor.get_feature_importance()
print(importance.head(10))
```

---

## Output Files

| File | Description |
|------|-------------|
| `feature_importance.csv` | Ranked feature importance scores |
| `predictions.csv` | Predicted vs actual values with errors |
| `metrics.csv` | Training and test set evaluation metrics |

---

## Code Availability

### Currently Available

| Component | Status |
|-----------|--------|
| CatBoost Prediction Model | ✅ Available |
| GUI Application | ✅ Available |
| Primary Training Dataset | ✅ Available |

### Upon Paper Acceptance

The following components will be released after the manuscript is accepted for publication:

| Component | Status |
|-----------|--------|
| Complete 20-model benchmarking code | ⏳ Pending |
| Statistical validation scripts | ⏳ Pending |
| SHAP/ALE/PDP/LIME analysis code | ⏳ Pending |
| External validation pipeline | ⏳ Pending |
| Uncertainty quantification module | ⏳ Pending |
| Figure generation scripts | ⏳ Pending |
| Hyperparameter configurations | ⏳ Pending |

---

## Experimental Environment

| Component | Specification |
|-----------|---------------|
| CPU | Intel Core Ultra 9 285H |
| RAM | 64 GB |
| OS | Windows 11 (AMD64) |
| Python | 3.13.5 |
| scikit-learn | 1.6.1 |
| CatBoost | 1.2.8 |
| XGBoost | 3.1.2 |
| LightGBM | 4.6.0 |

---

## Key Findings

1. **CatBoost outperforms 19 alternative algorithms** with R² = 0.885 ± 0.039 across 30 independent runs

2. **Curing age is the dominant predictor** (mean |SHAP| = 3.69 MPa), followed by superplasticizer content (1.73 MPa) and steel fiber efficiency (1.56 MPa)

3. **External validation demonstrates robust generalization** with only 15% performance degradation — substantially lower than the 20–40% typically reported in cross-dataset studies

4. **Prediction uncertainty below 6%** supports reliability for preliminary mix design applications

5. **Steel fiber volume of 2–3%** yields optimal flexural performance (μ = 41.99 ± 8.50 MPa)

---

## Limitations

- Model applicability constrained to fiber volume fractions below 8%
- Maximum curing age in training data is 360 days
- External dataset lacks multi-fiber type information
- Environmental factors (temperature, humidity) not explicitly incorporated

---

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

---

## Contact

For questions regarding the code or methodology:

📧 **Email**: hollisterwong@gmail.com

For code access requests before full release, please include:
- Institutional affiliation
- Research purpose
- Specific components needed

---

## Changelog

### v1.0.0 (2026-01)
- Initial release
- CatBoost prediction model
- GUI application
- Primary training dataset

### Planned Updates
- v1.1.0: Full benchmarking code (upon acceptance)
- v1.2.0: Interpretability analysis modules
- v1.3.0: External validation scripts

---

## Acknowledgments

We thank the researchers who made their experimental data publicly available, enabling this meta-analysis study.

---

*If you find any issues or have suggestions, please open an issue on GitHub.*
