import pandas as pd
import numpy as np
import os
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib

RAW_PATH = os.path.join("data", "processed.cleveland.data")
CLEANED_PATH = os.path.join("data", "heart_disease_cleaned.csv")
PREPROCESSOR_PATH = os.path.join("models", "preprocessor.pkl")

def load_data(path=RAW_PATH):
    columns = ["age","sex","cp","trestbps","chol","fbs","restecg","thalach","exang","oldpeak","slope","ca","thal","num"]
    df = pd.read_csv(path, names=columns, na_values="?", sep=",", skipinitialspace=True)
    return df

def build_preprocessor():
    numeric_cols = ["age","trestbps","chol","thalach","oldpeak"]
    categorical_cols = ["sex","cp","fbs","restecg","exang","slope","ca","thal"]
    numeric_transformer = Pipeline([("imputer", SimpleImputer(strategy="median")),("scaler", StandardScaler())])
    categorical_transformer = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),("onehot", OneHotEncoder(handle_unknown="ignore"))])
    preprocessor = ColumnTransformer([("num", numeric_transformer, numeric_cols),("cat", categorical_transformer, categorical_cols)], sparse_threshold=0)
    return preprocessor, numeric_cols, categorical_cols

def preprocess(df, preprocessor, numeric_cols, categorical_cols):
    df = df.copy()
    df["num"] = (df["num"] > 0).astype(int)
    X = df.drop(columns=["num"])
    y = df["num"]
    X_trans = preprocessor.fit_transform(X)
    ohe = preprocessor.named_transformers_['cat'].named_steps['onehot']
    cat_ohe_names = ohe.get_feature_names_out(categorical_cols).tolist()
    feature_names = numeric_cols + cat_ohe_names
    df_clean = pd.DataFrame(X_trans, columns=feature_names)
    df_clean["num"] = y.values
    return df_clean

def main():
    os.makedirs("models", exist_ok=True)
    os.makedirs("data", exist_ok=True)
    df = load_data()
    preprocessor, numeric_cols, categorical_cols = build_preprocessor()
    df_clean = preprocess(df, preprocessor, numeric_cols, categorical_cols)
    df_clean.to_csv(CLEANED_PATH, index=False)
    joblib.dump(preprocessor, PREPROCESSOR_PATH)
    print("Preprocessing complete.")

if __name__ == "__main__":
    main()
