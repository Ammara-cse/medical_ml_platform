# 🏥 Oncology Clinical Decision Support System

### AI-Powered Cancer Risk Assessment, Machine Learning Benchmarking & Clinical Decision Support

An interactive AI-powered clinical decision support platform designed to analyze patient diagnostic data, assess cancer risk, compare machine learning models, visualize complex medical datasets, and provide data-driven treatment recommendations.

## 🚀 Project Overview

The Oncology Clinical Decision Support System integrates machine learning and data analytics to support cancer risk assessment and clinical research.

The platform provides an interactive dashboard where users can perform individual patient assessments, upload batch patient records, evaluate multiple ML algorithms, visualize diagnostic patterns, and explore treatment recommendations based on similar patient profiles.

## ✨ Key Features

### 1. 🔬 Live Patient Risk Diagnosis
- Manual patient diagnostic parameter input.
- Predicts cancer risk using machine learning.
- Displays diagnostic verdict and risk probability.
- Provides an automated action recommendation.
- Supports batch patient data upload through CSV files.

### 2. 🤖 Multi-Model Diagnostic Benchmarking
- Logistic Regression
- Support Vector Machine (SVM)
- Multi-Layer Perceptron (MLP)
- Gradient Boosting
- Random Forest
- Scratch Perceptron implemented using NumPy.

Includes model performance evaluation, accuracy comparison, ROC-AUC analysis, training loss curves, and feature importance visualization.

### 3. 📊 Dimensionality Reduction & Visualization
- Principal Component Analysis (PCA)
- t-SNE
- 2D scatter plot visualization.
- Visual comparison of malignant and benign patient data.

### 4. 📐 PAC Learning Theoretical Bounds
- Calculates theoretical training sample requirements.
- Uses Probably Approximately Correct (PAC) learning theory.
- Interactive error and failure probability parameters.

### 5. 💊 Treatment Recommendation
- Collaborative Filtering-based recommendation.
- Identifies similar patient profiles.
- Suggests treatment regimens based on patient similarity and historical treatment patterns.

### 6. 🔐 Clinical Access Login
- Login interface for controlled application access.

## 🛠️ Tech Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Frontend / Dashboard | Streamlit |
| Machine Learning | Scikit-learn |
| Numerical Computing | NumPy |
| Data Processing | Pandas |
| Data Visualization | Plotly |
| Dimensionality Reduction | PCA, t-SNE |
| Version Control | Git & GitHub |

## 📂 Project Modules

1. Clinical Access Login
2. Patient Data Management
3. Live Cancer Risk Prediction
4. Multi-Model Benchmarking
5. PCA & t-SNE Visualization
6. PAC Learning Analysis
7. Collaborative Filtering Treatment Recommendation

## ⚙️ Installation & Setup

**1. Clone the repository**

```bash
git clone https://github.com/Ammara-cse/medical_ml_platform.git
```

**2. Navigate to the project directory**

```bash
cd medical_ml_platform
```

**3. Create a virtual environment**

```bash
python -m venv venv
```

**4. Activate the virtual environment**

Windows:

```bash
venv\Scripts\activate
```

**5. Install dependencies**

```bash
pip install -r requirements.txt
```

**6. Run the application**

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal.

## 📊 Dataset

The project uses breast cancer diagnostic features for machine learning-based classification.

The application supports CSV-based patient data upload for batch analysis.

## 🎯 Project Objectives

- Apply machine learning techniques to medical diagnostic datasets.
- Compare the performance of different classification algorithms.
- Visualize high-dimensional medical data.
- Explore PAC learning theoretical concepts.
- Demonstrate collaborative filtering for treatment recommendation.
- Develop an interactive and user-friendly clinical analytics platform.

## ⚠️ Disclaimer

This project is developed for educational and research purposes only. Predictions and recommendations are experimental and must not be used as a substitute for professional medical diagnosis or treatment decisions.

## 👩‍💻 Developer

**Ammara Sirkhot**

Computer Science Engineering Student

GitHub: [Ammara-cse](https://github.com/Ammara-cse)

---

⭐ If you find this project interesting, consider starring the repository!
