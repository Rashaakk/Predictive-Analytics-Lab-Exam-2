# Predictive Analytics Lab Exam-2
# Binary Classification using Logistic Regression
# Includes EDA, preprocessing, model building, evaluation, and decision boundary

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Load dataset
df = pd.read_csv("dataset.csv")

# Remove outlier in Feature1
df = df[df['Feature1'] < 5]

# ------------------ EDA ------------------
print("Shape:", df.shape)
print("\nMissing values:\n", df.isnull().sum())
print("\nData types:\n", df.dtypes)
print("\nSummary:\n", df.describe())
print("\nTarget distribution:\n", df['Target'].value_counts())

# ------------------ Preprocessing ------------------
df = df.dropna()
df['Target'] = df['Target'].map({'Yes': 1, 'No': 0})

# Features and target
X = df[['Feature1', 'Feature2']]
y = df['Target']

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ------------------ Model ------------------
model = LogisticRegression(class_weight='balanced')
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# ------------------ Evaluation ------------------
print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# ------------------ Decision Boundary ------------------
X_scaled = scaler.fit_transform(X)

model.fit(X_scaled, y)

x_min, x_max = X_scaled[:, 0].min() - 1, X_scaled[:, 0].max() + 1
y_min, y_max = X_scaled[:, 1].min() - 1, X_scaled[:, 1].max() + 1

xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.01),
                     np.arange(y_min, y_max, 0.01))

Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)

plt.contourf(xx, yy, Z, alpha=0.3)
plt.scatter(X_scaled[:, 0], X_scaled[:, 1], c=y)
plt.xlabel("Feature1")
plt.ylabel("Feature2")
plt.title("Decision Boundary")
plt.show()