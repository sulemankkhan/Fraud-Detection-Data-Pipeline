import pytest
import pandas as pd
import numpy as np
from src.pipeline import build_preprocessor

# 1. The Fixture: Generating isolated, in-memory mock data
@pytest.fixture
def mock_training_data():
    """Creates a tiny dataframe mimicking the feature output with missing values."""
    df = pd.DataFrame({
        'TransactionAmt': [100.0, 250.0, np.nan, 45.0, 500.0],
        'TransactionAmt_log': [4.6, 5.5, np.nan, 3.8, 6.2],
        'Amt_to_Group_Mean_Ratio': [1.0, 1.2, np.nan, 0.8, 2.1],
        'id_null_count': [0, 5, 2, 0, 8],
        'ProductCD': ['W', 'C', 'W', np.nan, 'H'],
        'card4': ['visa', 'mastercard', np.nan, 'visa', 'discover'],
        'card6': ['credit', 'debit', 'debit', np.nan, 'credit'],
        'DeviceType': ['desktop', 'mobile', np.nan, 'mobile', 'desktop']
    })
    return df

@pytest.fixture
def mock_inference_data():
    """Creates a tiny dataframe mimicking future data with UNSEEN categories."""
    df = pd.DataFrame({
        'TransactionAmt': [150.0, np.nan],
        'TransactionAmt_log': [5.0, np.nan],
        'Amt_to_Group_Mean_Ratio': [1.1, np.nan],
        'id_null_count': [1, 3],
        'ProductCD': ['W', 'Z'], # 'Z' is an unseen category
        'card4': ['visa', 'amex'], # 'amex' is an unseen category
        'card6': ['credit', 'charge'], # 'charge' is an unseen category
        'DeviceType': ['tablet', 'desktop'] # 'tablet' is an unseen category
    })
    return df

# 2. The Test: Prove the pipeline handles missing values and cold-start categories
# 2. The Test: Prove the pipeline handles missing values and cold-start categories
def test_pipeline_imputation_and_encoding(mock_training_data, mock_inference_data):
    # Define the columns exactly as we did in main.py
    numerical_columns = ['TransactionAmt', 'TransactionAmt_log', 'Amt_to_Group_Mean_Ratio', 'id_null_count']
    categorical_columns = ['ProductCD', 'card4', 'card6', 'DeviceType']
    
    # Initialize the preprocessor
    preprocessor = build_preprocessor(num_cols=numerical_columns, cat_cols=categorical_columns)
    
    # Step A - Fit and transform the mock_training_data
    # CRITICAL: We 'fit' the state (medians, categories) ONLY on the training data.
    X_train_processed = preprocessor.fit_transform(mock_training_data)
    
    # Step B - Transform the mock_inference_data
    # CRITICAL: We DO NOT call .fit() here. We apply the learned state to new data to prevent data leakage.
    X_inference_processed = preprocessor.transform(mock_inference_data)
    
    # Step C - Write the assert statements
    # We use pd.isna() because it robustly handles both NumPy arrays and Pandas objects without throwing type errors.
    # .any() checks the entire 2D matrix for a single True (meaning a NaN exists).
    assert not pd.isna(X_train_processed).any(), "FAIL: Training data still contains NaNs after imputation."
    
    assert not pd.isna(X_inference_processed).any(), "FAIL: Inference data contains NaNs. The OrdinalEncoder failed to handle unseen cold-start categories."