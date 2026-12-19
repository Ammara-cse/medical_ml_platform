# Medical ML Platform

An interactive Machine Learning platform for medical data analysis, predictive modelling, model benchmarking, and intelligent insights.

## Overview

Medical ML Platform is a Python-based machine learning application designed to explore medical data using different machine learning algorithms.

The platform provides an interactive dashboard for exploring predictive models, comparing their performance, and visualizing machine learning results.

## Features

- **Interactive Dashboard:** User-friendly interface for exploring ML functionality.
- **Machine Learning Models:** Implementation of linear models, SVM, neural networks, and ensemble methods.
- **Model Benchmarking:** Compare different machine learning approaches.
- **Dimensionality Reduction:** Explore PCA and other dimensionality reduction techniques.
- **Unsupervised Learning:** Explore clustering and recommendation techniques.
- **PAC Learning:** Calculate and analyze PAC learning-related metrics.
- **Automated Testing:** Test important machine learning components.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Interactive dashboard |
| NumPy | Numerical computing |
| Pandas | Data processing |
| Scikit-learn | Machine learning |
| Plotly | Data visualization |

## Project Structure

```text
medical_ml_platform/
│
├── Dockerfile/
├── app/
│   └── dashboard.py
│
├── src/
│   ├── engine/
│   └── utils/
│
├── tests/
│
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Ammara-cse/medical_ml_platform.git
```

### 2. Navigate to the project directory

```bash
cd medical_ml_platform
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the environment (Windows)

```powershell
.venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the application

```bash
streamlit run app/dashboard.py
```

## Testing

Run the test suite using:

```bash
pytest
```

## Future Improvements

- Improve model evaluation and comparison.
- Enhance dashboard functionality.
- Add additional visualization techniques.
- Improve model explainability.
- Expand automated testing.

## Disclaimer

This project is intended for educational and research purposes. It is not a clinically validated medical device and must not be used as a substitute for professional medical diagnosis or treatment.

## Author

**Ammara Sirkhot**

Computer Science Engineering Student

GitHub: [@Ammara-cse](https://github.com/Ammara-cse)
