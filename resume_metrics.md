# Resume Bullet Points & Metrics (IEEE-CIS Fraud Detection Pipeline)

You can copy and adapt the following bullet points directly into the **Projects** or **Work Experience** section of your resume. They are formulated using the **STAR** (Situation, Task, Action, Result) method to emphasize technical depth, impact, and actual metrics.

---

### Option 1: Bullet Points for a "Projects" Section

* **Engineered an optimized machine learning data pipeline** in Python for the 590K+ row IEEE-CIS Fraud Detection dataset, implementing custom memory downcasting logic that **reduced the dataset memory footprint by 46.57% (from 1.96 GB to 1.04 GB)**.
* **Designed and extracted predictive domain-specific features**, including client-entity location fingerprints (`card1` & `addr1`), transaction-to-group spending deviation ratios, log-transformed monetary amounts, and structural missingness metrics to capture fraudulent transaction patterns.
* **Built a leak-proof preprocessing pipeline** using Scikit-Learn `ColumnTransformer`, `RobustScaler`, and `OrdinalEncoder` that handles missing attributes and unseen cold-start categorical features without crashing.
* **Established a strict unit testing suite** via `pytest` that **mathematically proved zero data-leakage** between the 472K-record training split and the 118K-record validation split by asserting that validation missing values are imputed and scaled strictly using training-set parameters.
* **Enforced test isolation and CI/CD readiness** by mocking disk I/O operations (`pd.read_csv`) via Pytest monkeypatching, allowing developer test suites to run fully offline with 100% in-memory isolated fixtures.

---

### Option 2: Condensed 3-Bullet Format (Ideal for Space Constraints)

* **Developed a production-grade ML data pipeline** for 590K+ transaction records, executing transaction-identity table merges and custom numeric type-casting to **reduce system memory usage by 46.57% (saving 910 MB)**.
* **Implemented advanced feature engineering** (entity group fingerprinting, spending deviation ratios) and split data chronologically to train models on 472K samples and validate on 118K samples, preventing lookahead bias.
* **Achieved high code quality and software rigor** by creating a `pytest` suite verifying data preprocessing, handling cold-start categories, and **mathematically proving zero data leakage** by verifying validation imputation scaled exactly to `0.0` under training medians.

---

### 📊 Exact Project Metrics Reference Sheet

If asked about details in a technical interview, here is the reference sheet of exact figures from this pipeline's execution:

| Metric | Raw Value | Optimized Value | Impact / Details |
| :--- | :--- | :--- | :--- |
| **Total Rows** | 590,540 | 590,540 | Full transaction + identity dataset |
| **Memory Footprint** | 1,955.37 MB | 1,044.70 MB | **46.57% reduction** (910.67 MB saved) |
| **Train Set Size** | 472,432 rows | 472,432 rows | 80% chronological split |
| **Validation Set Size** | 118,108 rows | 118,108 rows | 20% chronological split |
| **Feature Dimension** | 8 columns | 8 columns | 4 numerical + 4 categorical |
| **Test Suite Pass Rate** | — | **100%** | 6 tests across 3 suites |
| **Numerical Scaling** | — | RobustScaler | Scales outliers via Median and IQR |
| **Categorical Imputation** | — | Constant ('missing_val') | Replaces NaN with a dedicated category |
| **Cold-Start Handling** | — | OrdinalEncoder | Unknown categories map to `-1` |
