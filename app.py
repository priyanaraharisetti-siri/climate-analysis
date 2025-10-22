# -----------------------------------------------------
# STREAMLIT DASHBOARD FOR CLIMATE MODEL FAILURE PREDICTION
# -----------------------------------------------------

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_curve, roc_auc_score
from imblearn.over_sampling import SMOTE

import warnings
warnings.filterwarnings("ignore")
st.set_option('deprecation.showPyplotGlobalUse', False)

# -----------------------------------------------------
# 1️⃣ Generate or Load Dataset
# -----------------------------------------------------
st.title("🌡️ Climate Model Failure Prediction Dashboard")

@st.cache_data
def generate_dataset(n_samples=800):
    np.random.seed(42)
    temperature = np.random.normal(loc=28, scale=5, size=n_samples)
    temperature = np.clip(temperature, 15, 40)
    mixing = np.random.normal(loc=0.9, scale=0.2, size=n_samples)
    mixing = np.clip(mixing, 0.5, 1.5)
    viscosity = np.random.normal(loc=1.4, scale=0.3, size=n_samples)
    viscosity = np.clip(viscosity, 0.8, 2.0)
    
    failure = []
    for t, m, v in zip(temperature, mixing, viscosity):
        prob_fail = 0.2
        if t > 32: prob_fail += 0.25
        if v > 1.6: prob_fail += 0.25
        if m > 1.1: prob_fail += 0.15
        prob_fail = min(prob_fail, 0.95)
        failure.append(np.random.choice([0,1], p=[1-prob_fail, prob_fail]))
    
    df = pd.DataFrame({
        'Temperature': np.round(temperature,2),
        'Mixing': np.round(mixing,2),
        'Viscosity': np.round(viscosity,2),
        'Failure': failure
    })
    return df

df = generate_dataset()
st.subheader("✅ Sample of Dataset")
st.dataframe(df.head())

# -----------------------------------------------------
# 2️⃣ Dataset Visualizations
# -----------------------------------------------------

st.subheader("📊 Dataset Analysis & Visualizations")
# Class Distribution
plt.figure(figsize=(5,4))
sns.countplot(x='Failure', data=df)
plt.title("Class Distribution")
st.pyplot()

# Pairplot
sns.pairplot(df, hue="Failure", palette="coolwarm")
plt.suptitle("Feature Relationships & Failure Distribution", y=1.02)
st.pyplot()

# Feature Stats
st.write("Feature Statistics:")
st.write(df.describe())

# -----------------------------------------------------
# 3️⃣ Feature & Label, Scaling, SMOTE
# -----------------------------------------------------
X = df[['Temperature','Mixing','Viscosity']]
y = df['Failure']
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

smote = SMOTE(random_state=42)
X_res, y_res = smote.fit_resample(X_scaled, y)

X_train, X_test, y_train, y_test = train_test_split(X_res, y_res, test_size=0.3, random_state=42)

# -----------------------------------------------------
# 4️⃣ Train Multiple Models
# -----------------------------------------------------
models = {
    "Random Forest": RandomForestClassifier(random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Logistic Regression": LogisticRegression(),
    "SVM": SVC(kernel='linear', probability=True),
    "KNN": KNeighborsClassifier(n_neighbors=5)
}

results = {}
probs = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    results[name] = acc
    if hasattr(model,"predict_proba"):
        probs[name] = model.predict_proba(X_test)[:,1]

# Best Model Selection
best_model_name = max(results, key=results.get)
best_model = models[best_model_name]
st.subheader(f"🏆 Best Model: {best_model_name}")
st.write(f"Accuracy: {round(results[best_model_name],3)}")

# -----------------------------------------------------
# 5️⃣ More Visualizations (Model Analysis)
# -----------------------------------------------------
# Accuracy Comparison
plt.figure(figsize=(8,5))
sns.barplot(x=list(results.keys()), y=list(results.values()), palette="viridis")
plt.title("Model Accuracy Comparison")
plt.ylabel("Accuracy")
plt.xticks(rotation=30)
st.pyplot()

# Confusion Matrix
y_pred_best = best_model.predict(X_test)
cm = confusion_matrix(y_test, y_pred_best)
plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title(f"Confusion Matrix - {best_model_name}")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
st.pyplot()

# ROC Curves
plt.figure(figsize=(7,5))
for name, model in models.items():
    if name in probs:
        fpr, tpr, _ = roc_curve(y_test, probs[name])
        auc = roc_auc_score(y_test, probs[name])
        plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.2f})")
plt.plot([0,1],[0,1],'k--')
plt.title("ROC Curve Comparison")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.grid(alpha=0.3)
st.pyplot()

# Feature Importance (Best Tree-Based Model)
if hasattr(best_model, "feature_importances_"):
    importances = best_model.feature_importances_
    features = X.columns
    plt.figure(figsize=(6,4))
    sns.barplot(x=importances, y=features, palette="crest")
    plt.title(f"Feature Importance - {best_model_name}")
    plt.xlabel("Importance Score")
    st.pyplot()

# -----------------------------------------------------
# 6️⃣ Prediction Section (User Input)
# -----------------------------------------------------
st.subheader("📝 Predict New Scenario")
temp = st.slider("Temperature (°C)", 15.0, 40.0, 28.0)
mix = st.slider("Mixing", 0.5, 1.5, 0.9)
visc = st.slider("Viscosity", 0.8, 2.0, 1.4)

if st.button("Predict"):
    new_input = np.array([[temp, mix, visc]])
    new_scaled = scaler.transform(new_input)
    pred = best_model.predict(new_scaled)[0]
    prob = best_model.predict_proba(new_scaled)[0][1]
    if pred==1:
        st.error(f"Prediction: FAIL (Probability: {prob:.2f})")
    else:
        st.success(f"Prediction: RUN SUCCESSFULLY (Probability: {prob:.2f})")
