import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np

# Load dataset
df = pd.read_csv("student_performance.csv")

# Create average score column (target variable)
df['average score'] = df[['Hours_Studied', 'Attendance', 'Previous_Score']].mean(axis=1)

# For demo: generate synthetic columns for hours, attendance, previous score
# (since dataset doesn’t have them originally)
np.random.seed(42)
df['Hours_Studied'] = np.random.randint(1, 12, size=len(df))
df['Attendance'] = np.random.randint(50, 100, size=len(df))
df['Previous_Score'] = np.random.randint(30, 90, size=len(df))

# Features (only 3 inputs)
X = df[['Hours_Studied', 'Attendance', 'Previous_Score']]
y = df['average score']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)

# Evaluate model
y_pred = model.predict(X_test)
print("R2 Score:", r2_score(y_test, y_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))

# Save trained model (optional if you want to use in Streamlit later)
import pickle
pickle.dump(model, open("student_model.pkl", "wb"))


import pickle
import streamlit as st

# Load saved model
model = pickle.load(open("student_model.pkl", "rb"))

st.title("Student Performance Predictor")

hours = st.number_input("Enter study hours:", min_value=0, max_value=12, value=5)
attendance = st.number_input("Enter attendance %:", min_value=0, max_value=100, value=80)
prev_score = st.number_input("Previous exam score:", min_value=0, max_value=100, value=60)

if st.button("Predict"):
    pred = model.predict([[hours, attendance, prev_score]])
    st.success(f" Predicted Final Score: {round(pred[0], 2)}")
    if pred[0] >= 40:
        st.info("Result: PASS")
    else:
        st.warning(" Result: FAIL")
