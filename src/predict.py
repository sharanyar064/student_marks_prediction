import joblib
import pandas as pd

# Load model
model = joblib.load("../model/marks_model.pkl")

# Create DataFrame with column names
new_student = pd.DataFrame({
    "hours": [6],
    "attendance": [88],
    "previous_marks": [78]
})

prediction = model.predict(new_student)

print("Predicted Marks:", prediction[0])
