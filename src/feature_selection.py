import pandas as pd
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE
from sklearn.linear_model import LogisticRegression

CLEANED_PATH = os.path.join("data", "heart_disease_cleaned.csv")
RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

def main():
    df = pd.read_csv(CLEANED_PATH)
    X = df.drop(columns=["num"])
    y = df["num"]
    rf = RandomForestClassifier(n_estimators=300, random_state=42)
    rf.fit(X, y)
    pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False).to_csv(os.path.join(RESULTS_DIR, "feature_importances.csv"))
    lr = LogisticRegression(max_iter=2000, solver='liblinear')
    rfe = RFE(estimator=lr, n_features_to_select=min(8, X.shape[1]))
    rfe.fit(X, y)
    selected = list(X.columns[rfe.support_])
    with open(os.path.join(RESULTS_DIR, "rfe_selected_features.txt"), "w") as f: f.write("\n".join(selected))
    print("Feature selection complete.")

if __name__ == "__main__":
    main()
