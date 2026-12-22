
import streamlit as st
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# ---------------- PAGE SETTINGS ----------------

st.set_page_config(
    page_title="Student Dropout Predictor",
    page_icon="🎓",
    layout="wide"
)

# ---------------- LOAD DATA ----------------

@st.cache_resource
def train_model():

    df = pd.read_csv("student_dropout.csv")

    X = df.drop(
        columns=["student_id", "final_gpa", "dropout"]
    )

    y = df["dropout"]

    categorical = [
        "gender",
        "international",
        "first_generation",
        "scholarship",
        "program",
        "tuition_debt"
    ]

    numerical = [
        col for col in X.columns
        if col not in categorical
    ]

    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), numerical),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical)
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model = Pipeline([
        ("preprocessing", preprocessor),
        ("classifier", LogisticRegression(max_iter=1000))
    ])

    model.fit(X_train, y_train)

   y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    
    return model, X, accuracy, precision, recall, f1, cm


model, X, accuracy, precision, recall, f1, cm = train_model()

# ---------------- DASHBOARD ----------------

st.title("🎓 Student Dropout Prediction System")

st.write(
    "A Machine Learning application to predict "
    "student dropout risk."
)

st.divider()

# Dashboard metrics

c1, c2, c3 = st.columns(3)

c1.metric("Total Students", "12,000")
c2.metric("Model Accuracy", f"{accuracy * 100:.2f}%")
st.subheader("📊 Model Performance")

c1, c2, c3 = st.columns(3)

c1.metric("Precision", f"{precision:.2%}")
c2.metric("Recall", f"{recall:.2%}")
c3.metric("F1 Score", f"{f1:.2%}")

st.write("### Confusion Matrix")

cm_df = pd.DataFrame(
    cm,
    index=["Actual: Continue", "Actual: Dropout"],
    columns=["Predicted: Continue", "Predicted: Dropout"]
)

st.dataframe(cm_df, use_container_width=True)
c3.metric("Algorithm", "Logistic Regression")

st.divider()

# ---------------- INPUT FORM ----------------

st.subheader("📋 Enter Student Details")

st.write("Fill in the student's academic and personal details.")

categorical = [
    "gender",
    "international",
    "first_generation",
    "scholarship",
    "program",
    "tuition_debt"
]

with st.form("prediction_form"):

    user_data = {}

    col1, col2 = st.columns(2)

    for i, feature in enumerate(X.columns):

        with (col1 if i % 2 == 0 else col2):

            label = feature.replace("_", " ").title()

            if feature in categorical:

                options = sorted(X[feature].unique().tolist())

                user_data[feature] = st.selectbox(
                    label,
                    options
                )

            else:

                user_data[feature] = st.number_input(
                    label,
                    min_value=float(X[feature].min()),
                    max_value=float(X[feature].max()),
                    value=float(X[feature].median())
                )

    submit = st.form_submit_button(
        "🔍 Predict Dropout Risk",
        use_container_width=True
    )

# ---------------- PREDICTION ----------------

if submit:

    input_data = pd.DataFrame(
        [user_data],
        columns=X.columns
    )

    prediction = model.predict(input_data)[0]

    probability = model.predict_proba(input_data)[0][1]

    st.divider()

    st.subheader("📊 Prediction Result")

    st.progress(float(probability))

    st.metric(
        "Dropout Probability",
        f"{probability * 100:.2f}%"
    )

    if prediction == 1:

        st.error("⚠️ HIGH DROPOUT RISK")

        st.write(
            "The model predicts that this student "
            "may drop out."
        )

    else:

        st.success("✅ LOW DROPOUT RISK")

        st.write(
            "The model predicts that this student "
            "may continue their studies."
        )

    st.caption(
        "This prediction is based on a synthetic dataset "
        "and is intended for educational purposes."
    )
