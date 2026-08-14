# Predictive Modeling Using Machine Learning - Data Science Internship Project

An interactive, web-based Data Science & Supervised Machine Learning Workbench designed for training, testing, hyperparameter tuning, and visual performance evaluation of predictive models.

---

## 📌 Project Overview

This Data Science project focuses on **Predictive Modeling using Machine Learning**. It provides a web workbench for working with supervised learning algorithms for both **Classification** (e.g., predicting heart disease risk, customer churn) and **Regression** (e.g., estimating house prices).

The project enables users to experiment with dataset parameters, select machine learning algorithms, train and test models, and inspect performance metrics like **Confusion Matrices**, **ROC Curves**, **Feature Importance**, and **Residual Plots**.

---

## ✨ Features & Capabilities

1. **Algorithms Supported**:
   - **Classification**: Logistic Regression, Decision Tree Classifier, Random Forest Classifier.
   - **Regression**: Linear & Ridge Regression, Decision Tree Regressor, Random Forest Regressor.
2. **Model Training & Testing**:
   - Configurable Train/Test Split Ratios (10% to 40%).
   - Adjustable Hyperparameters (e.g., Tree Depth, Number of Estimators/Trees, Learning Rate).
3. **Accuracy & Performance Diagnostics**:
   - **Classification Metrics**: Accuracy, Precision, Recall, F1-Score.
   - **Visualizations**: Interactive **Confusion Matrix Heatmap** and **ROC Curve** with **AUC Score**.
   - **Regression Metrics**: R² Score, RMSE, MSE, MAE, and **Actual vs Predicted Scatter Plots**.
   - **Feature Importance Breakdown**: Bar chart visualization of feature weights.
4. **Model Comparison Arena**: Side-by-side performance benchmarking across algorithms.
5. **Interactive Learning Guide**: Built-in reference explaining supervised learning principles.

---

## 📁 Directory & File Structure

```text
predictive-modeling-ds/
├── README.md               # Documentation, setup instructions & theoretical concepts
├── index.html              # Workbench user interface layout
├── css/
│   └── styles.css          # Styling, dark mode, and responsive layout CSS
└── js/
    ├── app.js              # UI interaction and event handling
    ├── ml-engine.js        # Machine Learning algorithms (Regression, Decision Trees, Random Forest, Metrics)
    ├── datasets.js         # Curated benchmark datasets for Classification and Regression
    └── visualization.js    # Canvas visualization module (Confusion Matrix, ROC Curve, Scatter plots)
```

---

## 🚀 How to Run the Project

### Workspace Location
The project is saved in your local workspace directory:
```
C:\Users\Rithik\.gemini\antigravity-ide\scratch\predictive-modeling-ds
```

### Running Locally

1. **Open a terminal/command prompt** and navigate to the project directory:
   ```bash
   cd C:\Users\Rithik\.gemini\antigravity-ide\scratch\predictive-modeling-ds
   ```

2. **Start a local HTTP server** (using Node.js `serve` or Python):
   - Using Node.js:
     ```bash
     npx serve . -p 8080
     ```
   - Or using Python:
     ```bash
     python -m http.server 8080
     ```

3. **View in your browser**:
   Open your browser and navigate to:
   ```
   http://localhost:8080
   ```

---

## 📊 Machine Learning Concepts Covered

1. **Train/Test Split**: Partitioning raw datasets into training (75-80%) and testing (20-25%) subsets to evaluate generalization on unseen data.
2. **Linear & Logistic Regression**: Mathematical optimization of linear coefficients using gradient descent and sigmoid decision thresholds.
3. **Decision Trees**: Non-linear hierarchical modeling using information gain/impurity criteria to split feature spaces.
4. **Random Forest**: Ensemble learning method combining multiple decision trees (bagging) to reduce variance and improve model accuracy.
5. **Confusion Matrix**: A $2 \times 2$ grid tracking True Positives (TP), False Positives (FP), True Negatives (TN), and False Negatives (FN).
6. **ROC Curve & AUC**: Receiver Operating Characteristic curve plotting True Positive Rate vs False Positive Rate across varying classification thresholds, quantified by Area Under Curve (AUC).
