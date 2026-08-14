import pytest
import pandas as pd
import numpy as np
from src.features import build_fresher_features

def test_build_fresher_features_with_ids():
    # Setup mock data with id_ columns
    df = pd.DataFrame({
        'TransactionAmt': [10.0, 20.0, 30.0, 100.0],
        'card1': [1001, 1001, 1002, 1002],
        'addr1': [150.0, np.nan, 200.0, 200.0],
        'id_01': [-5.0, np.nan, np.nan, 10.0],
        'id_02': [100.0, 200.0, np.nan, np.nan],
        'other_col': ['x', 'y', 'z', 'w']
    })
    
    # Run the feature builder
    df_features = build_fresher_features(df)
    
    # 1. Assert Log Transform
    np.testing.assert_array_almost_equal(
        df_features['TransactionAmt_log'].values,
        np.log1p(df['TransactionAmt']).values
    )
    
    # 2. Assert Synthetic Group Identifier
    # group 1: card1=1001, addr1=150.0 -> "1001_150.0"
    # group 2: card1=1001, addr1=nan -> "1001_-1.0"
    # group 3: card1=1002, addr1=200.0 -> "1002_200.0"
    # group 4: card1=1002, addr1=200.0 -> "1002_200.0"
    expected_groups = ["1001_150.0", "1001_-1.0", "1002_200.0", "1002_200.0"]
    assert list(df_features['card_addr_group']) == expected_groups
    
    # 3. Assert Deviation from Group Mean
    # Mean of "1002_200.0" group is (30.0 + 100.0) / 2 = 65.0
    # Amt_to_Group_Mean_Ratio for row 2 (index 2) should be 30.0 / (65.0 + 1e-5)
    # Amt_to_Group_Mean_Ratio for row 3 (index 3) should be 100.0 / (65.0 + 1e-5)
    expected_ratio_idx2 = 30.0 / (65.0 + 1e-5)
    expected_ratio_idx3 = 100.0 / (65.0 + 1e-5)
    assert df_features.loc[2, 'Amt_to_Group_Mean_Ratio'] == pytest.approx(expected_ratio_idx2)
    assert df_features.loc[3, 'Amt_to_Group_Mean_Ratio'] == pytest.approx(expected_ratio_idx3)
    
    # Mean of "1001_150.0" is 10.0
    assert df_features.loc[0, 'Amt_to_Group_Mean_Ratio'] == pytest.approx(10.0 / (10.0 + 1e-5))
    
    # 4. Assert Structural Missingness Indicator (id_null_count)
    # Row 0: id_01=-5.0, id_02=100.0 -> 0 nulls
    # Row 1: id_01=nan, id_02=200.0 -> 1 null
    # Row 2: id_01=nan, id_02=nan -> 2 nulls
    # Row 3: id_01=10.0, id_02=nan -> 1 null
    assert list(df_features['id_null_count']) == [0, 1, 2, 1]

def test_build_fresher_features_without_ids():
    # Setup mock data without any id_ columns
    df = pd.DataFrame({
        'TransactionAmt': [10.0, 20.0],
        'card1': [1001, 1002],
        'addr1': [150.0, 200.0]
    })
    
    df_features = build_fresher_features(df)
    
    # id_null_count should not exist if there are no id_ columns
    assert 'id_null_count' not in df_features.columns
    assert 'TransactionAmt_log' in df_features.columns
    assert 'card_addr_group' in df_features.columns
    assert 'Amt_to_Group_Mean_Ratio' in df_features.columns
