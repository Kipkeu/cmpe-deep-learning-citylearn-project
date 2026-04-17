# Multi-Building Heating Demand Forecasting with Deep Learning

## Project Overview

This project develops a **data-driven forecasting system** to predict **hourly heating demand** for residential buildings using historical time-series data. The focus is on **multi-building modeling**, correct **time-series evaluation**, and learning both **temporal** and **building-specific** patterns from data.

The project combines:

* building-level operational and indoor features
* neighborhood-level weather data
* classical machine learning baselines
* deep learning sequence models (LSTM)

A key contribution of this work is demonstrating how **building identity embeddings** and **per-building chronological splits** improve generalization and prevent overfitting in multi-entity time-series forecasting.

---

## Objectives

The main objectives of this project are:

* Predict **next-hour heating demand** using historical data
* Evaluate how different model classes handle temporal dynamics
* Compare **linear**, **non-linear**, and **sequence-based** models
* Address challenges in **multi-building datasets** (heterogeneity)
* Build a **reproducible ML pipeline** suitable for real-world and academic use

---

## Dataset Description

### Buildings

* **47 residential buildings**
* **8760 hourly samples per building** (1 year)
* **Total samples:** 411,720

Features include:

* indoor temperature and humidity
* non-shiftable electrical load
* domestic hot water demand
* cooling demand
* solar generation
* HVAC operational signals
* calendar features (hour, month, day type)

### Weather

* One shared **hourly weather dataset**
* Includes:

  * outdoor temperature
  * relative humidity
  * solar irradiance

### Target Variable

* **`heating_demand`** — hourly heating load

> Raw datasets are not included due to size/licensing. See reproduction steps below.

---

## Data Processing Pipeline

1. Load all building CSV files
2. Assign a unique building ID
3. Merge weather data by timestamp
4. Encode building identity (`building_idx`)
5. Combine into a unified dataset

This ensures consistency across all experiments.

---

## Experimental Design

### Train / Validation / Test Split

* **Per-building chronological split**

  * 80% training
  * 10% validation
  * 10% testing

This prevents:

* future data leakage
* cross-building leakage

Each model is evaluated only on **unseen future data**.

---

## Models Implemented

### 1. Linear Regression (Baseline)

* No temporal structure
* Simple reference model

### 2. Multilayer Perceptron (MLP)

* Fully connected neural network
* Captures non-linear relationships
* No temporal memory

### 3. Plain LSTM

* Sequence model using sliding windows
* Captures temporal dependencies
* No building differentiation

### 4. Embedding-Based LSTM (Final Model)

* Dual input:

  * time sequence
  * building embedding
* Learns:

  * temporal dynamics
  * building-specific behavior
* Best generalization performance

---

## Temporal Windowing

* Sliding windows used for LSTM models
* Each window predicts **next-hour demand**
* Configurable window size (e.g., 24 hours)
* Larger windows capture thermal inertia

---

## Training Strategy

* Scaling applied using **training data only**
* Early stopping to prevent overfitting
* Learning rate scheduling (neural models)

**Loss Function:**

* Mean Squared Error (MSE)

**Evaluation Metrics:**

* Mean Absolute Error (MAE)
* Root Mean Squared Error (RMSE)

---

## Repository Structure

```
cmpe-heating-forecasting/
├── src/
│   ├── data_loading.py
│   ├── preprocessing.py
│   ├── baseline_linear.py
│   ├── baseline_mlp.py
│   ├── lstm_plain.py
│   └── lstm_embedding.py
│
├── experiments/
│   ├── baseline_linear/
│   ├── baseline_mlp/
│   ├── lstm_plain/
│   └── lstm_embedding/
│
├── data/
│   └── raw/
│       └── vt_chittenden_county_neighborhood/
│           └── README.md
│
├── README.md
└── requirements.txt
```

Each experiment folder contains:

* `metrics.json`
* `predictions_test.csv`
* `plots/` (time series, residuals, etc.)
* `model/` (for neural networks)

---

## Reproducing the Experiments

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Add dataset

Place files in:

```
data/raw/vt_chittenden_county_neighborhood/
```

Required:

* `resstock-amy2018-2021-release-1-*.csv`
* `weather.csv`

### 3. Run models

```bash
python src/baseline_linear.py
python src/baseline_mlp.py
python src/lstm_plain.py
python src/lstm_embedding.py
```

### 4. Outputs

Results are saved in:
experiments/


---
## Baseline Models and Initial Results

To establish a reference point for evaluating more advanced models, several baseline approaches were implemented and evaluated using the same dataset and experimental protocol. These baselines are essential for understanding how model complexity and temporal modeling affect prediction performance.

All baseline models were trained and evaluated using:
- Per‑building chronological splits (80% train / 10% validation / 10% test),
- Identical feature sets,
- Identical evaluation metrics.

### Baseline Models

#### 1. Linear Regression
Linear regression serves as the simplest baseline. It models heating demand as a linear combination of input features without accounting for temporal dependencies or non‑linear relationships. Although simplistic, it provides a useful lower bound on performance.

**Characteristics:**
- No temporal context
- No non‑linear interactions
- Fast and deterministic training

#### 2. Multilayer Perceptron (MLP)
The MLP baseline introduces non‑linearity through fully connected neural network layers. This allows the model to capture more complex relationships between features but still treats each hourly observation independently.

**Characteristics:**
- Non‑linear feature modeling
- No explicit temporal memory
- Moderate model complexity

#### 3. Plain LSTM
The plain LSTM baseline introduces explicit temporal modeling using sliding windows of historical data. This model captures short‑term temporal dependencies but does not distinguish between different buildings.

**Characteristics:**
- Sequence‑based forecasting
- Captures short‑term temporal patterns
- Does not account for building‑specific behavior

---

### Quantitative Comparison of Baselines

| Model            | Temporal Modeling | Building Identity | Test MAE | Test RMSE |
|------------------|-------------------|-------------------|----------|-----------|
| Linear Regression | No                | No                | 2.37     | 3.70      |
| MLP               | No                | No                | 2.16     | 2.95      |
| Plain LSTM (24h)  | Yes               | No                | 1.76     | 2.35      |

---

### Interpretation of Baseline Results

Several clear trends emerge from the baseline comparison:

- **Linear regression performs the worst**, confirming that heating demand cannot be adequately captured by a simple linear relationship.
- **The MLP improves performance** by modeling non‑linear interactions between features, but its lack of temporal memory limits further gains.
- **The plain LSTM provides a substantial improvement**, demonstrating the critical importance of temporal modeling for heating demand forecasting.

This progression confirms that:
- Temporal structure plays a major role in heating demand,
- Ignoring past information significantly limits predictive accuracy.

---

### Sensible Baseline for Advanced Modeling

Among the baselines, the **plain LSTM** is the most appropriate reference model for further development. It establishes a strong temporal baseline while remaining simple enough to highlight the limitations that motivate more advanced architectures.

In particular, the plain LSTM still exhibits limitations because it:
- Treats all buildings identically,
- Cannot model building‑specific thermal behavior,
- Is prone to overfitting when applied to multi‑building datasets.

These limitations directly motivate the introduction of **building identity embeddings**, which are explored in the subsequent modeling stage.

---

### Transition to Advanced Models

The baseline results clearly demonstrate that both **non‑linear modeling** and **temporal context** are necessary for accurate heating demand prediction. However, they also reveal that additional structure is needed to handle the heterogeneity of multiple buildings.

The next modeling stage builds upon the plain LSTM by:
- Incorporating building‑level embeddings,
- Explicitly modeling building‑specific dynamics,
- Improving generalization across diverse residential units.

This embedding‑based LSTM is discussed in the following section.

---

## Embedding‑Based LSTM: Final Model

While the plain LSTM establishes the importance of temporal modeling, it still treats all buildings identically. In practice, residential buildings vary significantly in thermal characteristics, insulation quality, HVAC systems, occupant behavior, and response to weather conditions. Modeling all buildings with a single shared representation limits generalization performance.

To address this limitation, a **building identity embedding** was introduced, resulting in an **embedding‑based LSTM**.

### Model Design

The final model uses a dual‑input architecture:

- **Temporal input**: sliding windows of the previous 24 hours of scaled building and weather features.
- **Building identity input**: a learnable embedding that encodes building‑specific characteristics.

These inputs are concatenated and passed through a compact neural head to predict next‑hour heating demand.

Additional refinements were incorporated to improve stability and robustness:
- Per‑building chronological train/validation/test splits,
- Normalization of the target variable (heating demand),
- Learning‑rate scheduling and early stopping,
- Explicit isolation of temporal windows within each building.

---

### Final Model Performance

| Model                    | Temporal Modeling | Building Identity | Test MAE | Test RMSE |
|--------------------------|-------------------|-------------------|----------|-----------|
| Linear Regression         | No                | No                | 2.37     | 3.70      |
| MLP                      | No                | No                | 2.16     | 2.95      |
| Plain LSTM (24h window)  | Yes               | No                | 1.76     | 2.35      |
| **Embedding LSTM (24h)** | **Yes**           | **Yes**           | **0.91** | **1.30**  |

The embedding‑based LSTM achieves the lowest error across all models, reducing test MAE by approximately **50% relative to the linear baseline** and significantly outperforming both the MLP and plain LSTM.

---

### Interpretation and Modeling Improvements

The performance gains observed in the embedding‑based LSTM demonstrate that:

- Temporal context is essential for heating demand prediction.
- Non‑linear modeling alone is insufficient without sequence memory.
- Building heterogeneity must be explicitly modeled in multi‑building datasets.
- Embedding representations provide a compact and effective mechanism for capturing building‑specific behavior.

By combining temporal modeling with building identity awareness, the final model learns both shared heating dynamics and individual building responses to weather and operational signals.

---

## Applicability and Practical Relevance

The final embedding‑based LSTM is directly applicable to real‑world energy analytics tasks, including:
- Hourly heating demand forecasting for residential neighborhoods,
- Energy planning and load management,
- HVAC optimization and predictive control,
- Integration with smart grid and demand‑response systems.

Because the model requires only historical building data and weather inputs, it can be deployed in operational settings where future heating demand is unknown.

The learned building embeddings also enable adaptation to new neighborhoods or building stocks, making the approach suitable for scalable deployment across multiple regions.

---

## Limitations and Future Work

Several avenues exist for further improving this work:

- **Longer temporal windows** (e.g., 48–72 hours) to capture multi‑day thermal inertia.
- **Seasonal or regime‑specific models** to better handle winter and shoulder seasons.
- **Bidirectional or stacked LSTMs** to enhance temporal feature extraction.
- **Transformer‑based architectures** for long‑range dependency modeling.
- **Cross‑neighborhood transfer learning** to improve generalization to unseen building stocks.
- **Probabilistic forecasting** to quantify uncertainty in predictions.

These extensions represent natural next steps but are beyond the timeline frame of the current project.

---

## Conclusion

This project presents a robust and reproducible framework for **multi‑building heating demand forecasting**. By systematically progressing from simple baselines to an embedding‑based LSTM and refining training stability, the final model achieves strong predictive performance while maintaining interpretability and generalization. The resulting pipeline demonstrates best practices in time‑series modeling, multi‑entity learning, and experimental rigor, making it well suited for inclusion as part of a professional technical portfolio.

## Author

Developed as part of a deep learning and energy analytics course project at UBC Okanagan.

---

