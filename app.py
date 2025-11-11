import os
import joblib
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

# Paths - adjust if your files are named differently
MODEL_PATH = "kmeans_model.pkl"
SCALER_PATH = "scaler.pkl"

# Features expected by the model (order must match what scaler/model expect)
FEATURE_NAMES = [
    "Age",
    "Income",
    "Total_spending",
    "NumWebPurchases",
    "NumStorePurchases",
    "NumWebVisitsMonth",
    "Recency"
]

# Load model & scaler at startup
if not os.path.exists(MODEL_PATH) or not os.path.exists(SCALER_PATH):
    raise FileNotFoundError("model.pkl and scaler.pkl must be present in the app folder.")

model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

# Optional: persona map for clusters
PERSONA = {
    0: "Low-income browsers",
    1: "High-value dormant buyers",
    2: "Premium loyal spenders",
    3: "Low-income recent shoppers",
    4: "Engaged mid-income buyers",
    5: "Older cautious spenders"
}

@app.route("/")
def index():
    # render form UI
    return render_template("index.html", features=FEATURE_NAMES)

@app.route("/predict", methods=["POST"])
def predict():
    """
    Accepts JSON or form-encoded POST.
    Expects the keys in FEATURE_NAMES.
    Returns JSON: {"cluster": int, "persona": str, "cluster_prob": null}
    """
    data = request.get_json() if request.is_json else request.form

    # collect values in correct order
    vals = []
    missing = []
    for f in FEATURE_NAMES:
        v = data.get(f)
        if v is None or str(v).strip() == "":
            missing.append(f)
            vals.append(np.nan)
        else:
            try:
                vals.append(float(v))
            except ValueError:
                return jsonify({"error": f"Invalid value for {f}: {v}"}), 400

    # If any missing, return helpful error
    if any(np.isnan(vals)):
        return jsonify({"error": f"Missing or invalid values for: {', '.join([FEATURE_NAMES[i] for i,x in enumerate(vals) if np.isnan(x)])}"}), 400

    # scale and predict
    X = np.array(vals).reshape(1, -1)
    try:
        X_scaled = scaler.transform(X)
    except Exception as e:
        return jsonify({"error": f"Scaler transform failed: {str(e)}"}), 500

    try:
        cluster = int(model.predict(X_scaled)[0])
    except Exception as e:
        return jsonify({"error": f"Model predict failed: {str(e)}"}), 500

    persona = PERSONA.get(cluster, "Unknown")

    # Return result
    return jsonify({
        "cluster": cluster,
        "persona": persona
    })

if __name__ == "__main__":
    # For production use a WSGI server (gunicorn). For dev, debug True is ok.
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=True)
