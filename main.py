from src.ingestion import load_and_merge, split_temporal_data
from src.features import build_fresher_features
from src.pipeline import build_preprocessor

if __name__ == "__main__":
    print("--- Processing Training Data ---")
    raw_train = load_and_merge(
        transaction_path="data/train_transaction.csv",
        identity_path="data/train_identity.csv"
    )
    
    print("\n--- Creating Temporal Validation Split ---")
    train_df, val_df = split_temporal_data(raw_train, train_ratio=0.8)
    
    print("\n--- Engineering Features ---")
    train_features = build_fresher_features(train_df)
    val_features = build_fresher_features(val_df)
    
    # Define our column routes
    numerical_columns = ['TransactionAmt', 'TransactionAmt_log', 'Amt_to_Group_Mean_Ratio', 'id_null_count']
    categorical_columns = ['ProductCD', 'card4', 'card6', 'DeviceType'] # Example subset
    
    print("\n--- Applying Scikit-Learn Pipeline ---")
    preprocessor = build_preprocessor(num_cols=numerical_columns, cat_cols=categorical_columns)
    
    # CRITICAL: fit_transform on train, ONLY transform on val
    X_train_processed = preprocessor.fit_transform(train_features)
    X_val_processed = preprocessor.transform(val_features)
    
    print(f"Final Processed Train Matrix Shape: {X_train_processed.shape}")
    print(f"Final Processed Validation Matrix Shape: {X_val_processed.shape}")