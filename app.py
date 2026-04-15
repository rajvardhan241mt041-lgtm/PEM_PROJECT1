from flask import Flask, request, jsonify, render_template, send_from_directory
import joblib
import numpy as np
import os

app = Flask(__name__)

# Load models
model = joblib.load("best_leaching_model.pkl")
scaler = joblib.load("scaler.pkl")

@app.route("/", methods=["GET"])
def index():
    return send_from_directory("static", "index.html")

@app.route("/static/<path:path>")
def serve_static(path):
    return send_from_directory("static", path)

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.json
        metal_map = {'cu': 0, 'al': 1, 'pb': 2, 'cd_zn': 3, 'au': 4, 'li_co': 5, 'ni': 6}
        metal_id = metal_map.get(data.get("target_metal", "cu"), 0)
        
        # Expected features: Metal_ID, Lixiviant_Conc, Time_min, Temperature_C, Stirring_Speed, Ore_Grade
        features = [
            float(metal_id),
            float(data.get("lixiviant_conc", 1.0)),
            float(data.get("time_min", 60.0)),
            float(data.get("temperature_c", 60.0)),
            float(data.get("stirring_speed", 400.0)),
            float(data.get("ore_grade", 2.0))
        ]
        
        # Scale features
        features_scaled = scaler.transform([features])
        
        # Predict
        prediction = model.predict(features_scaled)[0]
        
        # Ensure bounds 0-100%
        result = max(0.0, min(100.0, prediction))
        return jsonify({"extraction_efficiency": round(result, 2), "status": "success"})

    except Exception as e:
        return jsonify({"error": str(e), "status": "error"}), 400

@app.route("/predict_graph", methods=["POST"])
def predict_graph():
    try:
        data = request.json
        metal_map = {'cu': 0, 'al': 1, 'pb': 2, 'cd_zn': 3, 'au': 4, 'li_co': 5, 'ni': 6}
        metal_id = metal_map.get(data.get("target_metal", "cu"), 0)
        
        base_features = [
            float(metal_id),
            float(data.get("lixiviant_conc", 1.0)),
            float(data.get("time_min", 60.0)),
            float(data.get("temperature_c", 60.0)),
            float(data.get("stirring_speed", 400.0)),
            float(data.get("ore_grade", 2.0))
        ]
        
        times = list(range(10, 160, 10)) # From 10 mins to 150 mins
        predictions = []
        
        for t in times:
            params = base_features.copy()
            params[2] = float(t) # Note: Time is now index 2, Metal_ID is index 0
            scaled = scaler.transform([params])
            pred = model.predict(scaled)[0]
            val = max(0.0, min(100.0, pred))
            predictions.append(round(val, 2))
            
        return jsonify({"times": times, "efficiencies": predictions, "status": "success"})
        
    except Exception as e:
        return jsonify({"error": str(e), "status": "error"}), 400

if __name__ == "__main__":
    app.run(debug=True, port=5000)
