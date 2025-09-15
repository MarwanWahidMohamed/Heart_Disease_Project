import pandas as pd
import os
import joblib
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.ensemble import RandomForestClassifier

CLEANED_PATH = os.path.join("data", "heart_disease_cleaned.csv")
BEST_RF_PATH = os.path.join("models", "rf_best.pkl")
os.makedirs("models", exist_ok=True)

def main():
    df=pd.read_csv(CLEANED_PATH); X=df.drop(columns=["num"]); y=df["num"]
    X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,stratify=y,random_state=42)
    rf=RandomForestClassifier(random_state=42)
    grid={"n_estimators":[100,200],"max_depth":[None,5,10],"min_samples_split":[2,4]}
    gs=GridSearchCV(rf,grid,scoring="f1",cv=4,n_jobs=-1,verbose=1); gs.fit(X_train,y_train)
    print("Best params",gs.best_params_); joblib.dump(gs.best_estimator_,BEST_RF_PATH)

if __name__=="__main__": main()
