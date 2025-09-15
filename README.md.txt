BY Marwan Wahid

Heart Disease Prediction

This project applies machine learning to the Cleveland Heart Disease dataset.
It covers preprocessing, PCA, feature selection, supervised and unsupervised learning, hyperparameter tuning, and a Streamlit web app.

Setup

Python 3.13 was used. Install dependencies with:
pip install -r requirements.txt

Usage

Preprocess the data:
python src/data_prep.py

Run notebooks 01–06 in order and save them.

Train models:
python src/train_models.py

Launch the Streamlit app:
streamlit run ui/app.py

Requirements
pandas>=2.2.0
numpy>=1.26.0
scikit-learn>=1.4.0
matplotlib>=3.8.0
seaborn>=0.13.0
joblib>=1.3.0
streamlit>=1.32.0
tqdm>=4.66.0
