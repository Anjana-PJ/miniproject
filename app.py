from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load trained model
model = pickle.load(open("model/CKD_model.pkl", "rb"))

# Feature order (must match model training)
features = [
    "age","bp","al","su","bgr",
    "bu","sc","sod","pot",
    "hemo","pcv","wc","rc"
]

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    try:

        # Collect input values
        input_values = []

        for f in features:
            value = request.form.get(f)
            input_values.append(float(value))

        # Convert to numpy array
        final_input = np.array([input_values])

        # Prediction
        pred = model.predict(final_input)[0]

        # Probability
        prob = model.predict_proba(final_input)[0][1]
        probability = round(prob * 100,2)


        # Result message
        if pred == 1:
            result = "Chronic Kidney Disease Detected"
        else:
            result = "No Chronic Kidney Disease Detected"


        # Medical Recommendation
        if probability >= 70:
            recommendation = "High risk detected. Please consult a nephrologist immediately and perform kidney function tests."
        elif probability >= 40:
            recommendation = "Moderate risk. It is recommended to monitor kidney parameters regularly and maintain hydration."
        else:
            recommendation = "Low risk. Maintain a balanced diet, good hydration, and regular health checkups."


        # Explainable AI message
        if pred == 1:
            explanation = "The model identified abnormal values in important kidney indicators such as blood urea, serum creatinine, hemoglobin, or glucose levels."
        else:
            explanation = "Most kidney related medical parameters appear within safe limits, so the model predicts a low risk of CKD."


        return render_template(
            "index.html",
            prediction_text=result,
            probability=probability,
            recommendation=recommendation,
            explanation=explanation
        )


    except Exception as e:
        print("Prediction error:", e)
        return render_template(
            "index.html",
            prediction_text="Error occurred during prediction"
        )


if __name__ == "__main__":
    app.run(debug=True)
