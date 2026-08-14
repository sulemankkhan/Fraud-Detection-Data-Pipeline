import pytest
import pandas as pd
import numpy as np
from src.ingestion import reduce_mem_usage, load_and_merge, split_temporal_data

def test_reduce_mem_usage():
    # Create a dataframe with diverse data types and values of varying magnitudes
    df = pd.DataFrame({
        'int_small': [1, 2, 3],
        'int_large': [100000, 200000, 300000],
        'float_val': [1.5, 2.5, 3.5],
        'cat_val': ['a', 'b', 'c'],
        'has_nan': [1.0, np.nan, 3.0]
    })
    
    # Run memory reduction
    df_reduced = reduce_mem_usage(df.copy())
    
    # Assert small integer was downcasted to int8 (c_min/c_max fit in int8)
    assert df_reduced['int_small'].dtype == np.int8
    
    # Assert large integer was downcasted to int32 (or int16 depending on range)
    # 300000 max fits in int32 (np.iinfo(np.int16).max is 32767)
    assert df_reduced['int_large'].dtype == np.int32
    
    # Assert float column was downcasted to float32
    assert df_reduced['float_val'].dtype == np.float32
    
    # Assert categorical column remains string/object type (same as original dtype)
    assert df_reduced['cat_val'].dtype == df['cat_val'].dtype
    
    # Assert NaN values are preserved correctly
    assert pd.isna(df_reduced.loc[1, 'has_nan'])
    assert df_reduced.loc[0, 'has_nan'] == pytest.approx(1.0)

def test_load_and_merge(monkeypatch):
    # Setup mock transaction and identity dataframes
    mock_transaction = pd.DataFrame({
        'TransactionID': [1001, 1002, 1003],
        'TransactionDT': [86400, 86450, 86500],
        'TransactionAmt': [15.0, 99.9, 250.0]
    })
    mock_identity = pd.DataFrame({
        'TransactionID': [1001, 1003],
        'id_01': [-5.0, np.nan],
        'DeviceType': ['mobile', 'desktop']
    })
    
    # Mock read_csv using monkeypatch
    def mock_read_csv(filepath_or_buffer, *args, **kwargs):
        path_str = str(filepath_or_buffer)
        if 'transaction' in path_str:
            return mock_transaction
        elif 'identity' in path_str:
            return mock_identity
        raise ValueError(f"Unexpected path during mock read: {path_str}")
        
    monkeypatch.setattr(pd, "read_csv", mock_read_csv)
    
    # Execute the load and merge
    df_merged = load_and_merge("dummy_path_transaction.csv", "dummy_path_identity.csv")
    
    # Verify the left join works correctly: 3 rows, TransactionID 1002 lacks identity values (NaN)
    assert len(df_merged) == 3
    assert list(df_merged['TransactionID']) == [1001, 1002, 1003]
    
    # Row 1002 should have NaN for id_01 and DeviceType
    assert pd.isna(df_merged.loc[1, 'id_01'])
    assert pd.isna(df_merged.loc[1, 'DeviceType'])
    
    # Row 1001 and 1003 should have correct merged values
    assert df_merged.loc[0, 'DeviceType'] == 'mobile'
    assert df_merged.loc[2, 'id_01'] == pytest.approx(-5.0) or pd.isna(df_merged.loc[2, 'id_01'])
    
    # Verify memory reduction took place (e.g. TransactionAmt downcasted to float32)
    assert df_merged['TransactionAmt'].dtype == np.float32

def test_split_temporal_data():
    # Setup dataframe with out-of-order TransactionDT
    df = pd.DataFrame({
        'TransactionID': [1, 2, 3, 4, 5],
        'TransactionDT': [500, 100, 300, 400, 200]
    })
    
    # Split using train_ratio = 0.8 (4 training samples, 1 validation sample)
    train_df, val_df = split_temporal_data(df, train_ratio=0.8)
    
    # The chronological order is TransactionDT: [100 (ID 2), 200 (ID 5), 300 (ID 3), 400 (ID 4), 500 (ID 1)]
    # Train should have IDs 2, 5, 3, 4
    # Val should have ID 1
    assert len(train_df) == 4
    assert len(val_df) == 1
    
    assert list(train_df['TransactionID']) == [2, 5, 3, 4]
    assert list(val_df['TransactionID']) == [1]
    
    # Index is sliced from sorted reset df, so train_df gets [0, 1, 2, 3] and val_df gets [4]
    assert list(train_df.index) == [0, 1, 2, 3]
    assert list(val_df.index) == [4]

