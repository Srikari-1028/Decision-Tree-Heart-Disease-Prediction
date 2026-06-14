# Decision-Tree-Heart-Disease-Prediction

# Decision Tree Classification - Heart Disease Prediction

## Project Overview

This project uses the Decision Tree Classification algorithm to predict whether a patient is likely to have heart disease based on various medical attributes. The model is trained using patient health data and can assist in identifying individuals at risk.

## Dataset

**Dataset Name:** Heart Disease Dataset

**Kaggle Dataset:**
https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset

### Features

* Age
* Sex
* Chest Pain Type (cp)
* Resting Blood Pressure (trestbps)
* Cholesterol (chol)
* Fasting Blood Sugar (fbs)
* Resting ECG Results (restecg)
* Maximum Heart Rate Achieved (thalach)
* Exercise Induced Angina (exang)
* ST Depression (oldpeak)
* Slope
* Number of Major Vessels (ca)
* Thalassemia (thal)

### Target Variable

* **target**

  * 0 = No Heart Disease
  * 1 = Heart Disease

---

## Problem Statement

Develop a machine learning model that can classify whether a patient is at risk of heart disease based on medical and diagnostic information.

---

## Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Scikit-Learn
* Jupyter Notebook

---

## Project Workflow

### 1. Import Required Libraries

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
```

### 2. Load Dataset

```python
df = pd.read_csv("heart.csv")
```

### 3. Data Exploration

* View dataset using `head()`
* Check data types
* Analyze statistical summary
* Identify missing values

### 4. Feature Selection

```python
X = df.drop("target", axis=1)
y = df["target"]
```

### 5. Split Dataset

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
```

### 6. Train Decision Tree Model

```python
from sklearn.tree import DecisionTreeClassifier

model = DecisionTreeClassifier(
    criterion="gini",
    max_depth=4,
    random_state=42
)

model.fit(X_train, y_train)
```

### 7. Predictions

```python
y_pred = model.predict(X_test)
```

### 8. Model Evaluation

```python
from sklearn.metrics import accuracy_score

accuracy = accuracy_score(y_test, y_pred)
print(accuracy)
```

Evaluation Metrics:

* Accuracy Score
* Confusion Matrix
* Precision
* Recall
* F1 Score

### 9. Decision Tree Visualization

```python
from sklearn.tree import plot_tree

plot_tree(
    model,
    feature_names=X.columns,
    class_names=["No Disease", "Disease"],
    filled=True
)
```

---

## Results

The Decision Tree model successfully classifies patients into heart disease and non-heart disease categories. The visualization helps understand how decisions are made based on patient attributes.

---

## Project Structure

```text
Decision-Tree-Heart-Disease-Prediction/
│
├── Decision_Tree.ipynb
├── heart.csv
├── README.md
└── requirements.txt
```

---

## Requirements

```text
pandas
numpy
matplotlib
scikit-learn
jupyter
```

---

## Installation

Clone the repository:

```bash
git clone https://github.com/yourusername/Decision-Tree-Heart-Disease-Prediction.git
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run Jupyter Notebook:

```bash
jupyter notebook
```

---

## Learning Outcomes

* Understanding Decision Tree Classification
* Gini Index and Entropy
* Information Gain
* Classification Problems
* Model Evaluation Techniques
* Tree Visualization

---

## Future Improvements

* Hyperparameter Tuning
* Random Forest Implementation
* Feature Engineering
* Cross Validation
* Model Comparison with Other Algorithms

---

## Author

**A. Srikari**

Machine Learning & AI Enthusiast
