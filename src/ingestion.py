import pandas as pd
import numpy as np
from typing import Tuple

import pandas as pd
import numpy as np

def reduce_mem_usage(df: pd.DataFrame) -> pd.DataFrame:
    start_mem = df.memory_usage().sum() / 1024**2
    print(f"Initial memory usage: {start_mem:.2f} MB")
    
    for col in df.columns:
        # 1. Explicitly check if the column is actually numeric
        if pd.api.types.is_numeric_dtype(df[col]):
            col_type = df[col].dtype
            c_min = df[col].min()
            c_max = df[col].max()
            
            # 2. Safely downcast integers
            if str(col_type)[:3] == 'int':
                if c_min > np.iinfo(np.int8).min and c_max < np.iinfo(np.int8).max:
                    df[col] = df[col].astype(np.int8)
                elif c_min > np.iinfo(np.int16).min and c_max < np.iinfo(np.int16).max:
                    df[col] = df[col].astype(np.int16)
                elif c_min > np.iinfo(np.int32).min and c_max < np.iinfo(np.int32).max:
                    df[col] = df[col].astype(np.int32)
                elif c_min > np.iinfo(np.int64).min and c_max < np.iinfo(np.int64).max:
                    df[col] = df[col].astype(np.int64)  
            
            # 3. Safely downcast floats
            else:
                if c_min > np.finfo(np.float32).min and c_max < np.finfo(np.float32).max:
                    df[col] = df[col].astype(np.float32)
                else:
                    df[col] = df[col].astype(np.float64)

    end_mem = df.memory_usage().sum() / 1024**2
    print(f"Memory usage after downcasting: {end_mem:.2f} MB")
    return df
    
def load_and_merge(transaction_path: str, identity_path: str) -> pd.DataFrame:
    """
    Loads transaction and identity datasets, merges them via Left Join, 
    and applies memory optimization.
    """
    print(f"Loading {transaction_path} and {identity_path}...")
    
    # Read raw CSVs
    df_trans = pd.read_csv(transaction_path)
    df_id = pd.read_csv(identity_path)
    
    # Left join on TransactionID
    print("Executing Left Join...")
    df_merged = pd.merge(df_trans, df_id, on='TransactionID', how='left')
    
    # Optimize memory footprint
    df_merged = reduce_mem_usage(df_merged)
    
    return df_merged

def split_temporal_data(df: pd.DataFrame, train_ratio: float = 0.8) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Splits the training dataset chronologically based on TransactionDT
    to prevent lookahead bias.
    """
    # Sort strictly by the time delta
    df = df.sort_values('TransactionDT').reset_index(drop=True)
    
    split_index = int(len(df) * train_ratio)
    
    train_df = df.iloc[:split_index].copy()
    val_df = df.iloc[split_index:].copy()
    
    return train_df, val_df