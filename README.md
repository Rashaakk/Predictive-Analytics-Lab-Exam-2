# Predictive-Analytics-Lab-Exam-2
# Predictive Analytics Lab Exam-2

## 📌 Objective
The objective of this lab exam is to perform a binary classification task using the given dataset and evaluate the performance of the model.

---

## 📊 Dataset Description
The dataset contains three columns:
- Feature1 (continuous numerical feature)
- Feature2 (numerical feature)
- Target (categorical: Yes/No)

After preprocessing:
- Shape: (1019, 3)
- Missing values in Target column were removed

---

## 🔍 Exploratory Data Analysis (EDA)

### Basic Information:
- Feature1 and Feature2 have no missing values
- Target column had 20 missing values which were removed

### Summary Statistics:
- Feature1 ranges from 1.25 to 2.0
- Feature2 ranges from 400 to 640

### Target Distribution:
- No: 784
- Yes: 215  

The dataset is imbalanced, with more "No" values than "Yes".

---

## 🤖 Model Used
- Logistic Regression
- Data scaling done using StandardScaler
- Train-Test Split: 80% training and 20% testing

---

## 📈 Model Performance

### Accuracy:
0.535 (53.5%)

### Confusion Matrix:
[[79 78]
[15 28]]


### Classification Report:
- Class 0 (No) has higher precision
- Class 1 (Yes) has lower precision but better recall
- Performance affected due to class imbalance

---

## 📉 Decision Boundary

The decision boundary shows how the model separates the two classes:

![Decision Boundary](decision_boundary.png)

---

## ⚠️ Observations
- Dataset is imbalanced
- Model performs better for class "No"
- Accuracy is moderate due to overlapping feature values

---

## 🛠️ Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn

---

## ✅ Conclusion
A Logistic Regression model was successfully built and evaluated.  
The model achieved moderate accuracy due to class imbalance and overlapping data points.