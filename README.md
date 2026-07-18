# Bank Marketing Term Deposit Predictor

An end-to-end machine learning classification pipeline designed to predict whether a bank client will subscribe to a term deposit. Built using Python, Scikit-Learn, Pandas, and Seaborn, this project emphasizes robust preprocessing, target leakage prevention, and hyperparameter optimization.

## 🚀 Key Features & Pipeline Steps

* **Exploratory Data Analysis (EDA):** Complete data profile checking for missing values, distribution mapping of the highly imbalanced target variable (`y`), and correlation matrix visualizations.
* **Feature Engineering & Leakage Prevention:** Crucially dropped the `duration` attribute and redundant collinear economic features (`emp.var.rate`, `nr.employed`) to eliminate target leakage and ensure realistic real-world deployment evaluation.
* **Data Preprocessing:** Implemented One-Hot Encoding for categorical features and `StandardScaler` for continuous numeric values.
* **Class Imbalance Management:** Integrated balanced class weights directly into the algorithm to address the severe skew in subscription outcomes.
* **Hyperparameter Tuning:** Conducted a stratified `GridSearchCV` optimization focusing strictly on maximizing the model's F1-score.
* **Model Serialization:** Exported the final trained Random Forest model and the data scaler using `joblib` for immediate integration into downstream production inference environments.

## 📦 Project Structure

* `Project1_Skillfied.ipynb`: Interactive Jupyter Notebook containing data visualizations, heatmaps, and step-by-step code execution.
* `project1_skillfied.py`: Executable pure Python script version of the full pipeline.
* `optimized_bank_marketing_model.pkl`: The final trained and serialized Random Forest Classifier.
* `numerical_scaler.pkl`: The trained `StandardScaler` artifact required for preparing new inference data.

## 🛠️ Requirements & Libraries
* Python 3.x
* Pandas
* NumPy
* Scikit-Learn
* Seaborn
* Matplotlib
* Joblib
