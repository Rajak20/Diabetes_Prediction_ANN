# 🩺 Diabetes Prediction Using Neural Network

## 📌 Project Overview

This project is a **Diabetes Prediction Web Application** developed using Deep Learning (Artificial Neural Network) and Streamlit. It predicts the likelihood of diabetes based on patient health information and medical indicators.

The application provides an interactive and user-friendly interface where users can enter health-related details and receive a model-based prediction along with a probability score.

## 🚀 Features

- Predicts diabetes using a trained Neural Network model.
- Modern and interactive Streamlit user interface.
- Accepts seven health-related input features.
- Uses StandardScaler for feature scaling.
- Displays prediction results and probability scores.
- Provides an easy-to-use patient information dashboard.

## 🧠 Machine Learning Model

**Algorithm:** Artificial Neural Network (ANN)

**Framework:** TensorFlow / Keras

**Preprocessing:** StandardScaler

### Input Features

The model uses the following seven input features:

| Feature | Description |
|---|---|
| Gender | Patient's gender |
| Age | Patient's age |
| Hypertension | History of hypertension (0/1) |
| Heart Disease | History of heart disease (0/1) |
| BMI | Body Mass Index |
| HbA1c Level | Glycated hemoglobin level |
| Blood Glucose Level | Blood glucose measurement |

### Output

The application provides:
- Diabetes prediction (Positive / Negative).
- Model-generated diabetes probability score.
- Visual interpretation of the prediction.

## 🛠️ Technologies Used

- Python
- TensorFlow / Keras
- Scikit-learn
- Pandas
- NumPy
- Streamlit
- Pickle

## 📂 Project Structure

```text
Diabetes-Prediction/
│
├── app.py
├── diabetes_nn_model.keras
├── scaler (7).pkl
├── requirements.txt
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_LINK
```

### 2. Navigate to the Project Folder

```bash
cd Diabetes-Prediction
```

### 3. Install Required Libraries

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit Application

```bash
streamlit run app.py
```

### 5. Open the Application

The application will open in your browser at:

```text
http://localhost:8501
```

## 📊 Model Files

- `diabetes_nn_model.keras` – Trained Neural Network model.
- `scaler (7).pkl` – StandardScaler used for preprocessing input data.

## 🌐 Live Demo

**Application Link:** YOUR_STREAMLIT_APP_LINK

## 📸 Application Preview

Add screenshots of your Streamlit application here to showcase the user interface and prediction results.

## ⚠️ Disclaimer

This application is developed for educational and machine learning demonstration purposes only. Its predictions are not a medical diagnosis and should not replace professional medical advice.

## 👨‍💻 Author

**Rajak M**

If you find this project interesting, don't forget to ⭐ the repository!

---

**Thank you for visiting my project!** 🚀
