import pandas as pd
import os
import joblib
import numpy as np
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve

RAW_PATH = os.path.join("data", "processed.cleveland.data")
PREPROCESSOR_PATH = os.path.join("models", "preprocessor.pkl")
FINAL_MODEL_PATH = os.path.join("models", "final_model.pkl")
METRICS_PATH = os.path.join("results", "evaluation_metrics.txt")
FIGS_DIR = os.path.join("results", "figs")
os.makedirs("models", exist_ok=True); os.makedirs("results", exist_ok=True); os.makedirs(FIGS_DIR, exist_ok=True)

columns = ["age","sex","cp","trestbps","chol","fbs","restecg","thalach","exang","oldpeak","slope","ca","thal","num"]

def evaluate(model, X_test, y_test):
    y_pred = model.predict(X_test)
    res = {"accuracy": accuracy_score(y_test,y_pred),"precision": precision_score(y_test,y_pred,zero_division=0),"recall": recall_score(y_test,y_pred,zero_division=0),"f1": f1_score(y_test,y_pred,zero_division=0)}
    if hasattr(model,"predict_proba"): res["roc_auc"] = roc_auc_score(y_test, model.predict_proba(X_test)[:,1])
    else: res["roc_auc"] = np.nan
    return res

def plot_roc(model,X_test,y_test,name):
    if not hasattr(model,"predict_proba"): return
    y_prob = model.predict_proba(X_test)[:,1]
    fpr,tpr,_=roc_curve(y_test,y_prob)
    plt.plot(fpr,tpr,label=name)
    plt.plot([0,1],[0,1],"k--")
    plt.legend(); plt.savefig(os.path.join(FIGS_DIR,f"roc_{name}.png")); plt.close()

def main():
    df=pd.read_csv(RAW_PATH,names=columns,na_values="?",sep=",",skipinitialspace=True)
    df["num"]=(df["num"]>0).astype(int)
    X=df.drop(columns=["num"]); y=df["num"]
    X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,stratify=y,random_state=42)
    preprocessor=joblib.load(PREPROCESSOR_PATH)
    classifiers={"LogisticRegression":LogisticRegression(max_iter=2000,solver="liblinear"),"DecisionTree":DecisionTreeClassifier(random_state=42),"RandomForest":RandomForestClassifier(n_estimators=300,random_state=42),"SVM":SVC(kernel="rbf",probability=True,random_state=42)}
    results={}; best_f1=-1; best=None; best_name=None
    for name,clf in classifiers.items():
        pipe=Pipeline([("preprocessor",preprocessor),("clf",clf)])
        pipe.fit(X_train,y_train)
        scores=evaluate(pipe,X_test,y_test)
        results[name]=scores
        if scores["f1"]>best_f1: best_f1=scores["f1"]; best=pipe; best_name=name
        plot_roc(pipe,X_test,y_test,name)
    with open(METRICS_PATH,"w") as f:
        for name,sc in results.items():
            f.write(name+"\n")
            [f.write(f"  {k}: {v}\n") for k,v in sc.items()]
            f.write("\n")
    joblib.dump(best,FINAL_MODEL_PATH)
    print("Training complete. Best:",best_name)

if __name__=="__main__": main()
