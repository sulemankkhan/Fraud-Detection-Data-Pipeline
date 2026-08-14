from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler, OrdinalEncoder

def build_preprocessor(num_cols: list, cat_cols: list) -> ColumnTransformer:
    """
    Builds a Scikit-Learn ColumnTransformer to process numerical and categorical features safely.
    """
    # 1. Numerical Pipeline: Fill missing with median, scale outliers with RobustScaler
    num_pipeline = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', RobustScaler())
    ])

    # 2. Categorical Pipeline: Fill missing with 'missing_val', encode with OrdinalEncoder
    # We use handle_unknown='use_encoded_value' to prevent crashes on cold-start unseen categories.
    cat_pipeline = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='missing_val')),
        ('encoder', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))
    ])

    # 3. Combine into a single preprocessor
    preprocessor = ColumnTransformer(transformers=[
        ('num', num_pipeline, num_cols),
        ('cat', cat_pipeline, cat_cols)
    ], remainder='drop') # Drop any columns we don't explicitly route

    return preprocessor