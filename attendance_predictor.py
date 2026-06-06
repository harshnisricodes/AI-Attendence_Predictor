import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Sample dataset (you can replace with real data)
data = {
    "previous_attendance": [90, 80, 70, 60, 50, 85, 95, 75],
    "absent_days": [2, 5, 8, 10, 12, 3, 1, 6],
    "future_attendance": [88, 78, 68, 58, 48, 83, 93, 73]
}

df = pd.DataFrame(data)

# Features and target
X = df[["previous_attendance", "absent_days"]]
y = df["future_attendance"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Model
model = LinearRegression()
model.fit(X_train, y_train)

# Prediction
print("AI Attendance Predictor")
prev = float(input("Enter previous attendance: "))
absent = float(input("Enter number of absent days: "))

prediction = model.predict([[prev, absent]])

print("Predicted Future Attendance:", prediction[0])