from flask import Flask, request, render_template
import pickle
import numpy as np

app = Flask(__name__)

# Load model safely
try:
    model = pickle.load(open("model/CKD_model.pkl", "rb"))
    print("Model loaded successfully")
except Exception as e:
    print("Error loading model:", e)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        features = ['age', 'bp', 'al', 'su', 'bgr', 'bu', 'sc', 'sod', 'pot',
                    'hemo', 'pcv', 'wc', 'rc']

        input_data = [float(request.form[f]) for f in features]

        pred = model.predict([input_data])[0]

        # Try probability safely
        try:
            prob = model.predict_proba([input_data])[0][1]
            percentage = round(prob * 100, 2)
            result = f"CKD Present ({percentage}%)" if pred == 1 else f"CKD Not Present ({percentage}%)"
        except:
            result = "CKD Present" if pred == 1 else "CKD Not Present"

        return render_template("index.html", prediction_text=result)

    except Exception as e:
        print("Prediction error:", e)
        return render_template("index.html", prediction_text="Error occurred. Check terminal.")

if __name__ == "__main__":
    app.run(debug=True)
