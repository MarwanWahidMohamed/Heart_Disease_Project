import streamlit as st
import os
import joblib
import pandas as pd

MODEL_PATH=os.path.join("models","final_model.pkl")
st.set_page_config(page_title="Heart Disease Predictor",layout="centered")
st.title("Heart Disease Predictor")

if not os.path.exists(MODEL_PATH): st.error("Train model first."); st.stop()
model=joblib.load(MODEL_PATH)

with st.form("input"):
    age=st.number_input("age",1,120,54); sex=st.selectbox("sex",options=[0,1],index=1)
    cp=st.selectbox("cp",options=[1,2,3,4]); trestbps=st.number_input("trestbps",80,200,130)
    chol=st.number_input("chol",100,600,250); fbs=st.selectbox("fbs",options=[0,1])
    restecg=st.selectbox("restecg",options=[0,1,2]); thalach=st.number_input("thalach",70,250,150)
    exang=st.selectbox("exang",options=[0,1]); oldpeak=st.number_input("oldpeak",0.0,6.0,1.0,step=0.1)
    slope=st.selectbox("slope",options=[1,2,3]); ca=st.selectbox("ca",options=[0,1,2,3]); thal=st.selectbox("thal",options=[3,6,7])
    sub=st.form_submit_button("Predict")

if sub:
    X=pd.DataFrame([{"age":age,"sex":sex,"cp":cp,"trestbps":trestbps,"chol":chol,"fbs":fbs,"restecg":restecg,"thalach":thalach,"exang":exang,"oldpeak":oldpeak,"slope":slope,"ca":ca,"thal":thal}])
    proba=model.predict_proba(X)[0,1]; pred=model.predict(X)[0]
    st.metric("Probability of disease",f"{proba:.3f}"); st.write("Predicted class:",int(pred))

st.subheader("Batch predictions"); upl=st.file_uploader("Upload CSV",type=["csv"])
if upl:
    dfu=pd.read_csv(upl); exp=["age","sex","cp","trestbps","chol","fbs","restecg","thalach","exang","oldpeak","slope","ca","thal"]
    if all(c in dfu.columns for c in exp):
        preds=model.predict(dfu[exp]); probs=model.predict_proba(dfu[exp])[:,1]
        dfu["pred_class"]=preds; dfu["pred_proba"]=probs; st.dataframe(dfu.head())
        st.download_button("Download",dfu.to_csv(index=False).encode(),"predictions.csv")
