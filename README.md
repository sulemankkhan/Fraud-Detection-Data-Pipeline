# Fraud Detection Data Pipeline (IEEE-CIS)

An end-to-end, high-performance **Data Pipeline** designed for the **IEEE-CIS Fraud Detection** dataset (Vesta). This pipeline implements strict software engineering rigor, optimized memory utilization, temporal data splitting to prevent lookahead bias, and a safe, leak-proof Scikit-Learn preprocessing workflow.

---

## 🚀 Key Performance Metrics
These metrics were collected by running the pipeline end-to-end on the complete raw dataset of **590,540 rows**:

* **Raw Data Memory Footprint**: `1,955.37 MB` (1.96 GB)
* **Optimized Data Memory Footprint**: `1,044.70 MB` (1.04 GB)
* **Memory Reduction**: **`46.57%`** (910.67 MB saved via custom numeric/integer safe downcasting)
* **Training Matrix Shape**: `(472,432, 8)` (80% chronological split)
* **Validation Matrix Shape**: `(118,108, 8)` (20% chronological split)

---

## 🛠️ Architecture & Core Modules

The codebase is structured into modular, testable packages in the `src/` directory:

```text
├── Data/                   # Directory containing raw CSV files (ignored in VCS)
├── src/
│   ├── __init__.py
│   ├── ingestion.py        # Loading, Left Merging, Memory Downcasting, Temporal Splitting
│   ├── features.py         # Advanced feature engineering & aggregations
│   └── pipeline.py         # Scikit-Learn ColumnTransformer pipeline
├── tests/
│   ├── conftest.py         # Pytest path resolution settings
│   ├── test_ingestion.py   # Ingestion module unit tests
│   ├── test_features.py    # Feature engineering unit tests
│   └── test_pipeline.py    # Pipeline transformation & mathematical leakage tests
├── main.py                 # E2E pipeline driver script
└── pyproject.toml          # Project configuration & dependency management
```

### 1. Ingestion & Optimization (`src/ingestion.py`)
* **Memory Optimization**: The `reduce_mem_usage` function dynamically downcasts integer columns to the smallest suitable NumPy dtype (`int8`, `int16`, `int32`, `int64`) and float columns to `float32`/`float64` without data truncation.
* **Join Mechanics**: Executes a robust Left Join of transaction data with identity records on `TransactionID`.
* **Temporal Splitting**: Chronologically sorts records by `TransactionDT` and performs a clean temporal split (default 80/20) to prevent lookahead bias and emulate real-world production settings.

### 2. Domain-Specific Feature Engineering (`src/features.py`)
Engineers four highly predictive domain-specific features:
* **`TransactionAmt_log`**: Log-transformed transaction amounts to mitigate heavy right-skewed monetary distributions.
* **`card_addr_group`**: Combined fingerprinted group signature (`card1` and `addr1`) representing card/location entities.
* **`Amt_to_Group_Mean_Ratio`**: Transaction amount divided by its entity group mean (plus `1e-5` zero-division guardrail) to detect anomalous spending behavior.
* **`id_null_count`**: Structural missingness metric summing missing values across identity attributes (`id_`), acting as a strong signal for fraud.

### 3. Preprocessing Pipeline (`src/pipeline.py`)
Constructs a Scikit-Learn `ColumnTransformer` featuring:
* **Numerical Pipeline**: Missing values imputed using `SimpleImputer(strategy='median')` and scaled using `RobustScaler` to handle outliers.
* **Categorical Pipeline**: Missing values imputed with a constant `'missing_val'` label and encoded using `OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)` to prevent cold-start crashes on unseen production categories.

---

## 🧪 Testing & Software Rigor

Unit tests are written with `pytest` and adhere to strict engineering standards:

1. **Test Isolation**: Tests run entirely offline. Large raw CSV files from the `Data/` directory are never loaded. Instead, lightweight in-memory Pandas DataFrames are injected.
2. **Mock Ingestion**: `pd.read_csv` is mocked dynamically using Pytest's `monkeypatch` to simulate file loading and verify merge operations in memory.
3. **Mathematical Leakage Proof**: `tests/test_pipeline.py` verifies that data transformation statistics are fit **strictly** on the training split:
   - Asserts that the imputer's learned parameters match the training medians.
   - Asserts that when the inference/validation set contains NaNs, the transformed values are mapped to exactly `0.0` (since `RobustScaler` centers the data using the training median, i.e., `(training_median - training_median) / scale = 0.0`).
   - Asserts that unknown categories in validation map to `-1` without refitting or crashing.

---

## 💻 Getting Started

### Prerequisites
Install dependencies using `pip` or your favorite package manager:
```bash
pip install -r requirements.txt
```

### Run the Pipeline
Run the driver script to load, process, split, and transform the full dataset:
```bash
python main.py
```

### Run the Tests
Run the test suite with verbose output:
```bash
pytest -v
```
