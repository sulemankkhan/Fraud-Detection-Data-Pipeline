import pandas as pd
import numpy as np

def build_fresher_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Creates intuitive, domain-specific features for fraud detection.
    Expects a DataFrame that has already been merged and downcasted.
    """
    # Create a clean copy to avoid SettingWithCopy warnings
    df = df.copy()

    # 1. Domain Feature: Log-Transform the Transaction Amount
    # Fraud models struggle with massive outliers in monetary values.
    df['TransactionAmt_log'] = np.log1p(df['TransactionAmt'])

    # 2. Synthetic Group Identifier
    # Combining card type and address to fingerprint a user's device/location entity.
    df['card_addr_group'] = df['card1'].astype(str) + "_" + df['addr1'].fillna(-1).astype(str)

    # 3. Aggregation Feature: Deviation from Group Mean
    # Fraudsters usually test amounts that deviate from a user's normal spending habits.
    group_means = df.groupby('card_addr_group')['TransactionAmt'].transform('mean')
    df['Amt_to_Group_Mean_Ratio'] = df['TransactionAmt'] / (group_means + 1e-5) # 1e-5 prevents division by zero

    # 4. Structural Missingness Indicator
    # In Vesta's dataset, the absence of identity data is often a stronger signal than the data itself.
    id_cols = [col for col in df.columns if col.startswith('id_')]
    if id_cols:
        df['id_null_count'] = df[id_cols].isnull().sum(axis=1)

    return df