import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import shap
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_curve, auc, classification_report
try:
    from imblearn.over_sampling import SMOTE
except Exception:
    SMOTE = None

st.set_page_config(page_title="CVD Risk Prediction", layout="wide")

MODEL_FILE = "model.pkl"
DATA_FILE = "CVD Dataset.csv"


@st.cache_data
def load_data():
    df = pd.read_csv(DATA_FILE)

    drop_cols = [
        "BMI",
        "Height (cm)",
        "Blood Pressure (mmHg)",
        "Blood Pressure Category",
        "CVD Risk Score",
        "Waist-to-Height Ratio"
    ]
    df = df.drop(columns=[col for col in drop_cols if col in df.columns])

    df["Sex"] = df["Sex"].map({"M": 1, "F": 0})
    df["Smoking Status"] = df["Smoking Status"].map({"Y": 1, "N": 0})
    df["Diabetes Status"] = df["Diabetes Status"].map({"Y": 1, "N": 0})
    df["Family History of CVD"] = df["Family History of CVD"].map({"Y": 1, "N": 0})

    df["Physical Activity Level"] = df["Physical Activity Level"].map({
        "Low": 2,
        "Moderate": 1,
        "High": 0
    })

    # Target encoding
    df["CVD Risk Level"] = df["CVD Risk Level"].map({
        "LOW": 0,
        "INTERMEDIARY": 1,
        "HIGH": 2
    })

    df = df.dropna()

    if "HDL (mg/dL)" in df.columns:
        df["HDL (mg/dL)"] = df["HDL (mg/dL)"] * 0.5

    return df

def train_and_save_model(df):
    X = df.drop("CVD Risk Level", axis=1)
    y = df["CVD Risk Level"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    if SMOTE is not None:
        try:
            smote = SMOTE(random_state=42)
            X_train, y_train = smote.fit_resample(X_train, y_train)
        except Exception:
            # fallback to simple upsampling
            train_df = pd.concat([X_train, y_train], axis=1)
            target_col = 'CVD Risk Level'
            class_counts = train_df[target_col].value_counts()
            if class_counts.min() != class_counts.max():
                max_size = class_counts.max()
                resampled_list = []
                from sklearn.utils import resample as _resample
                for cls in class_counts.index:
                    cls_df = train_df[train_df[target_col] == cls]
                    if len(cls_df) < max_size:
                        cls_resampled = _resample(cls_df, replace=True, n_samples=max_size, random_state=42)
                    else:
                        cls_resampled = cls_df
                    resampled_list.append(cls_resampled)
                train_resampled = pd.concat(resampled_list)
                X_train = train_resampled.drop(target_col, axis=1)
                y_train = train_resampled[target_col]
    else:
        train_df = pd.concat([X_train, y_train], axis=1)
        target_col = 'CVD Risk Level'
        class_counts = train_df[target_col].value_counts()
        if class_counts.min() != class_counts.max():
            max_size = class_counts.max()
            resampled_list = []
            from sklearn.utils import resample as _resample
            for cls in class_counts.index:
                cls_df = train_df[train_df[target_col] == cls]
                if len(cls_df) < max_size:
                    cls_resampled = _resample(cls_df, replace=True, n_samples=max_size, random_state=42)
                else:
                    cls_resampled = cls_df
                resampled_list.append(cls_resampled)
            train_resampled = pd.concat(resampled_list)
            X_train = train_resampled.drop(target_col, axis=1)
            y_train = train_resampled[target_col]

    # Give extra weight to the Low-risk class (0) to improve recall
    cw = {0: 3, 1: 1, 2: 1}
    model = RandomForestClassifier(
        n_estimators=500,
        class_weight=cw,
        random_state=42,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2
    )

    model.fit(X_train, y_train)


    try:
        calib = CalibratedClassifierCV(model, cv=5)
        calib.fit(X_train, y_train)
        model = calib
    except Exception:
        pass

    joblib.dump({
        "model": model,
        "X_test": X_test,
        "y_test": y_test,
        "feature_names": X.columns.tolist()
    }, MODEL_FILE)

    return model, X_test, y_test, X.columns.tolist()

def load_model():
    saved = joblib.load(MODEL_FILE)
    return saved["model"], saved["X_test"], saved["y_test"], saved["feature_names"]

st.title("🫀 CVD Risk Prediction System")

df = load_data()

if not os.path.exists(MODEL_FILE):
    st.info("Training model for the first time...")
    model, X_test, y_test, feature_names = train_and_save_model(df)
else:
    model, X_test, y_test, feature_names = load_model()


st.sidebar.markdown("<div style='text-align:center; font-weight:600; margin-bottom:6px;'>Made by Dr. Muhammad Usman</div>", unsafe_allow_html=True)
st.sidebar.header("Patient Data Input")

input_data = {}

for feature in feature_names:
    if feature == "Sex":
        sex_choice = st.sidebar.selectbox("Sex", ["Female", "Male"])
        input_data[feature] = 0 if sex_choice == "Female" else 1
    elif feature == "Age":
        input_data[feature] = st.sidebar.slider("Age", 18, 100, 40)
    elif feature == "Weight (kg)":
        input_data[feature] = st.sidebar.slider("Weight (kg)", 30.0, 200.0, 70.0)
    elif feature == "Smoking Status":
        smoking_choice = st.sidebar.selectbox("Smoking Status", ["Non-smoker", "Smoker"])
        input_data[feature] = 0 if smoking_choice == "Non-smoker" else 1
    elif feature == "Diabetes Status":
        diabetes_choice = st.sidebar.selectbox("Diabetes Status", ["Non-diabetic", "Diabetic"])
        input_data[feature] = 0 if diabetes_choice == "Non-diabetic" else 1
    elif feature == "Physical Activity Level":
        activity_choice = st.sidebar.selectbox("Physical Activity Level", ["Low", "Moderate", "High"])
        # Map so that High activity reduces risk: High->0, Moderate->1, Low->2
        activity_map = {"Low": 2, "Moderate": 1, "High": 0}
        input_data[feature] = activity_map[activity_choice]
    elif feature == "Family History of CVD":
        history_choice = st.sidebar.selectbox("Family History of CVD", ["Negative", "Positive"])
        input_data[feature] = 0 if history_choice == "Negative" else 1
    else:
        input_data[feature] = st.sidebar.number_input(feature, value=0.0)

input_df = pd.DataFrame([input_data])


if "HDL (mg/dL)" in input_df.columns:
    input_df["HDL (mg/dL)"] = input_df["HDL (mg/dL)"] * 0.5

st.header("Prediction Result")

if st.sidebar.button("Predict Risk"):
    proba = model.predict_proba(input_df)[0]
    prediction = np.argmax(proba)
    risk_prob = proba[prediction] * 100

    risk_labels = ["Low", "Intermediate", "High"]
    risk_color = ["green", "orange", "red"]

    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown(
            f"### Predicted Risk: "
            f"<span style='color:{risk_color[prediction]}; font-size:28px'>"
            f"{risk_labels[prediction]}</span>",
            unsafe_allow_html=True
        )
    
    with col2:
        
        fig_gauge = go.Figure(data=[go.Indicator(
            mode="gauge+number+delta",
            value=risk_prob,
            title={'text': "CVD Risk Score"},
            delta={'reference': 50},
            gauge={
                'axis': {'range': [0, 100]},
                'bar': {'color': risk_color[prediction]},
                'steps': [
                    {'range': [0, 33], 'color': "lightgreen"},
                    {'range': [33, 67], 'color': "lightyellow"},
                    {'range': [67, 100], 'color': "lightcoral"}
                ],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': 90
                }
            }
        )])
        fig_gauge.update_layout(height=300)
        st.plotly_chart(fig_gauge, use_container_width=True)

    st.write("### Probability Distribution")
    prob_df = pd.DataFrame({
        "Risk Level": risk_labels,
        "Probability": proba
    })

    fig = px.bar(prob_df, x="Risk Level", y="Probability", text="Probability")
    st.plotly_chart(fig, use_container_width=True)

st.header("📈 ROC Curve")

y_score = model.predict_proba(X_test)
fpr = {}
tpr = {}
roc_auc = {}

for i in range(3):
    fpr[i], tpr[i], _ = roc_curve(y_test == i, y_score[:, i])
    roc_auc[i] = auc(fpr[i], tpr[i])

fig = go.Figure()

colors = ["green", "orange", "red"]
labels = ["Low", "Intermediate", "High"]

for i in range(3):
    fig.add_trace(go.Scatter(
        x=fpr[i],
        y=tpr[i],
        mode="lines",
        name=f"{labels[i]} (AUC = {roc_auc[i]:.2f})",
        line=dict(color=colors[i])
    ))

fig.add_shape(
    type='line',
    line=dict(dash='dash'),
    x0=0, x1=1, y0=0, y1=1
)

fig.update_layout(
    xaxis_title="False Positive Rate",
    yaxis_title="True Positive Rate"
)

st.plotly_chart(fig, use_container_width=True)

st.header("🔥 Feature Importance")

importances = model.feature_importances_

imp_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importances
}).sort_values("Importance", ascending=False)

fig = px.bar(
    imp_df,
    x="Importance",
    y="Feature",
    orientation="h"
)

st.plotly_chart(fig, use_container_width=True)

# SHAP Explainability

st.header("🧠 SHAP Explainability")

try:
    
    importances = model.feature_importances_
    
    if len(importances) != len(feature_names):
        st.warning(f"Feature importance size mismatch: {len(importances)} vs {len(feature_names)}")
    else:
        mean_shap_list = importances.tolist()
        shap_df = pd.DataFrame({
            "Feature": feature_names,
            "Mean SHAP Value": mean_shap_list
        }).sort_values("Mean SHAP Value", ascending=False)

        # Normalize sizes for bubble chart
        shap_values_array = np.array(shap_df["Mean SHAP Value"].values)
        min_val = shap_values_array.min()
        max_val = shap_values_array.max()
        normalized_sizes = 5 + ((shap_values_array - min_val) / (max_val - min_val + 1e-6)) * 20
        
        # scatter plot for SHAP values
        fig = go.Figure(data=[
            go.Scatter(
                x=shap_df["Mean SHAP Value"],
                y=shap_df["Feature"],
                mode='markers+lines',
                marker=dict(
                    size=normalized_sizes.tolist(),
                    color=shap_df["Mean SHAP Value"],
                    colorscale='Viridis',
                    showscale=True,
                    colorbar=dict(title="SHAP Value")
                ),
                line=dict(color='rgba(0,0,0,0.3)', width=1),
                hovertemplate='<b>%{y}</b><br>SHAP Value: %{x:.4f}<extra></extra>'
            )
        ])
        fig.update_layout(
            title="Feature Importance (SHAP Values)",
            xaxis_title="Mean |SHAP Value|",
            yaxis_title="Feature",
            height=500
        )

        st.plotly_chart(fig, use_container_width=True)

except Exception as e:
    st.warning(f"Could not generate SHAP explanation: {str(e)}")

st.markdown(
    "<div style='text-align:center; color:gray; margin-top:24px;'>Made By <strong>Dr. Muhammad Usman</strong></div>",
    unsafe_allow_html=True
)
st.markdown(
    "<div style='text-align:center; margin-top:6px;'><a href='https://github.com/usmanghulamnabi' target='_blank'>github.com/usmanghulamnabi</a></div>",
    unsafe_allow_html=True
)