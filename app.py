from flask import Flask, request, jsonify
import joblib
import numpy as np

# Create Flask app
app = Flask(__name__)

# Load trained model
model = joblib.load("../model/marks_model.pkl")


@app.route("/")
def home():
    return "Student Marks Prediction API is Running!"


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()

        hours = data["hours"]
        hours_array = np.array([[hours]])

        prediction = model.predict(hours_array)

        return jsonify({
            "study_hours": hours,
            "predicted_marks": round(float(prediction[0]), 2)
        })

    except Exception as e:
        return jsonify({"error": str(e)})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
