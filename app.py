
from flask import Flask, request, jsonify
import joblib
import numpy as np
import os

app = Flask(__name__)

# Get the directory where app.py is located
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load the trained model and scaler
try:
    model_path = os.path.join(BASE_DIR, "logistic_regression_model.joblib")
    scaler_path = os.path.join(BASE_DIR, "scaler.joblib")

    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)

    print("Model and scaler loaded successfully!")

except Exception as e:
    raise RuntimeError(f"Failed to load model or scaler: {e}")


# Expected feature order
FEATURE_NAMES = [
    'Pregnancies',
    'Glucose',
    'BloodPressure',
    'SkinThickness',
    'Insulin',
    'BMI',
    'DiabetesPedigreeFunction',
    'Age'
]


@app.route('/', methods=['GET'])
def home():
    return jsonify({
        "message": "Diabetes Prediction API is running",
        "status": "success"
    })


@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json(silent=True)

        if not isinstance(data, dict):
            return jsonify({
                "error": "Invalid JSON input",
                "status": "error"
            }), 400

        # Check for missing features
        missing_features = [
            feature for feature in FEATURE_NAMES
            if feature not in data
        ]

        if missing_features:
            return jsonify({
                "error": "Missing features: " + ", ".join(missing_features),
                "status": "error"
            }), 400

        # Extract features in the correct order
        input_features = [
            float(data[feature]) for feature in FEATURE_NAMES
        ]

        # Validate numerical values
        if not np.all(np.isfinite(input_features)):
            return jsonify({
                "error": "All feature values must be finite numbers",
                "status": "error"
            }), 400

        # Convert input into NumPy array
        features_array = np.array(
            [input_features],
            dtype=float
        )

        # Scale input features
        scaled_features = scaler.transform(features_array)

        # Make prediction
        prediction = int(model.predict(scaled_features)[0])

        probability = float(
            model.predict_proba(scaled_features)[0][1]
        )

        return jsonify({
            "prediction": prediction,
            "diabetes_probability": probability,
            "status": "success"
        })

    except (ValueError, TypeError) as e:
        return jsonify({
            "error": str(e),
            "status": "error"
        }), 400

    except Exception as e:
        app.logger.exception("Prediction failed")

        return jsonify({
            "error": "Prediction failed. Check server logs.",
            "status": "error"
        }), 500


if __name__ == '__main__':
    port = int(os.environ.get("PORT", 5000))
    app.run(host='0.0.0.0', port=port)
