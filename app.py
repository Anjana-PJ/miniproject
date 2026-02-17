from flask import Flask, request, jsonify,render_template
import joblib
import numpy as np
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

# Load trained model
model = joblib.load("model/ckd_model.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json
    
    # Convert input values to list
    features = np.array([list(data.values())])
    
    prediction = model.predict(features)
    
    result = "CKD Detected" if prediction[0] == 1 else "No CKD"
    
    return jsonify({"prediction": result})



if __name__ == "__main__":
    app.run(debug=True)

