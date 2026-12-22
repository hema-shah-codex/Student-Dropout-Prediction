# 🎓 Student Dropout Prediction System

An interactive Machine Learning web application that predicts the likelihood of university student dropout using academic, personal and financial information.

## 🚀 Live Demo

[**Click here to try the Student Dropout Prediction System**](https://student-dropout-prediction-jpmww8zytsybn5mhkppfuq.streamlit.app/)

## 📸 Screenshots

### 1. Student Dashboard

![Student Dashboard](student%20dashboard.jpeg)

### 2. Student Details

![Student Details](student%20details.jpeg)

### 3. Prediction Result

![Prediction Result](prediction%20result.jpeg)

## 🧪 Prediction Examples

### Low Dropout Risk Prediction

![Low Risk Prediction](low-risk-prediction.jpeg)

### High Dropout Risk Prediction

![High Risk Prediction](high-risk-prediction.jpeg)


## ✨ Features

- Interactive Streamlit dashboard.
- Student information input form.
- Machine Learning-based dropout prediction.
- Dropout probability displayed in percentage.
- High Risk / Low Risk classification.
- Model performance evaluation.

## 🧠 Machine Learning

**Algorithm:** Logistic Regression

**Problem Type:** Binary Classification

**Target Variable:** `dropout`

- `0` = Student continues studies.
- `1` = Student drops out.

### Dataset

- 12,000 synthetic student records.
- 23 columns.
- No missing values.
- 8 university programs.

The model excludes `student_id`, `final_gpa` and `dropout` from input features to prevent target leakage.

## 🛠️ Technologies Used

- Python
- Pandas
- Scikit-learn
- Streamlit
- Logistic Regression

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/hema-shah-codex/Student-Dropout-Prediction.git
```

### 2. Open the Project Folder

```bash
cd Student-Dropout-Prediction
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Application

```bash
streamlit run app.py
```

## 📊 Model Evaluation

The Logistic Regression model was evaluated using a test dataset of 2,400 student records.

### Performance Metrics

| Metric | Score |
|---|---:|
| Accuracy | 91.58% |
| Precision | 83.13% |
| Recall | 77.46% |
| F1-score | 80.20% |

### Confusion Matrix

| | Predicted Continue | Predicted Dropout |
|---|---:|---:|
| Actual Continue | 1789 | 83 |
| Actual Dropout | 119 | 409 |

The model achieved 91.58% accuracy on the test dataset.


## ⚠️ Disclaimer

This project uses a synthetic dataset created for educational and machine learning practice. Its predictions should not be used to make real-world decisions about students.

## 👩‍💻 Author

**Hema Shah**

GitHub: [hema-shah-codex](https://github.com/hema-shah-codex)

**Project Repository:** [Student Dropout Prediction System](https://github.com/hema-shah-codex/Student-Dropout-Prediction)
