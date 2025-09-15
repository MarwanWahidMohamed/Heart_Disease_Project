import pandas as pd
import os
import joblib
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

CLEANED_PATH = os.path.join("data", "heart_disease_cleaned.csv")
PCA_PATH = os.path.join("models", "pca_model.pkl")
FIGS_DIR = os.path.join("results", "figs")
os.makedirs(FIGS_DIR, exist_ok=True)

def main():
    df = pd.read_csv(CLEANED_PATH)
    X = df.drop(columns=["num"]).values
    y = df["num"].values
    n_components = min(X.shape[1], 10)
    pca = PCA(n_components=n_components, random_state=42)
    pca.fit(X)
    explained = pca.explained_variance_ratio_
    cumvar = np.cumsum(explained)
    plt.figure(figsize=(8,5))
    plt.plot(range(1, len(explained)+1), explained, marker='o')
    plt.plot(range(1, len(cumvar)+1), cumvar, marker='x')
    plt.xlabel('PC'); plt.ylabel('Variance Ratio')
    plt.savefig(os.path.join(FIGS_DIR, "pca_explained_variance.png"))
    plt.close()
    pca2 = PCA(n_components=2, random_state=42)
    X2 = pca2.fit_transform(X)
    plt.figure(figsize=(7,6))
    plt.scatter(X2[:,0], X2[:,1], c=y, alpha=0.7)
    plt.savefig(os.path.join(FIGS_DIR, "pca_2d.png"))
    plt.close()
    joblib.dump(pca, PCA_PATH)
    print("PCA complete.")

if __name__ == "__main__":
    main()
