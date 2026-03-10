from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

model = pickle.load(open("model/CKD_model.pkl", "rb"))
imputer = pickle.load(open("model/imputer.pkl", "rb"))

features = [
    "age","bp","al","su","bgr",
    "bu","sc","sod","pot",
    "hemo","pcv","wbcc","rbcc"
]

@app.route("/")
def home():

    form_values = {}
    for f in features:
        form_values[f] = request.args.get(f)

    return render_template("index.html", form_values=form_values)

@app.route("/predict", methods=["POST"])
def predict():
    try:
        input_values = []
        for f in features:
            value = request.form.get(f)
            input_values.append(float(value))

        final_input = np.array([input_values])
        final_input = imputer.transform(final_input)

        pred = model.predict(final_input)[0]
        prob = model.predict_proba(final_input)[0][1]
        probability = round(prob * 100, 2)

        if pred == 1:
            result = "Chronic Kidney Disease Detected"
        else:
            result = "No Chronic Kidney Disease Detected"

        if probability >= 70:
            risk_level = "High Risk"
            recommendation = "High risk detected. Please consult a nephrologist immediately."
        elif probability >= 40:
            risk_level = "Moderate Risk"
            recommendation = "Moderate risk. Monitor kidney parameters regularly."
        else:
            risk_level = "Low Risk"
            recommendation = "Low risk. Maintain a healthy lifestyle and regular checkups."

        if pred == 1:
            explanation = "Abnormal values in kidney indicators such as blood urea, creatinine, hemoglobin, or glucose levels influenced the prediction."
        else:
            explanation = "Most kidney-related parameters appear within safe limits, leading to a low-risk prediction."

        return render_template(
            "index.html",
            prediction_text=result,
            probability=probability,
            risk_level=risk_level,
            recommendation=recommendation,
            explanation=explanation,
            form_values=request.form  # <-- keeps values
        )

    except Exception as e:
        print("Prediction error:", e)
        return render_template("index.html", prediction_text="Error occurred during prediction")

@app.route("/details")
def details():

    probability = request.args.get("probability")
    risk_level = request.args.get("risk_level")
    recommendation = request.args.get("recommendation")
    explanation = request.args.get("explanation")

    # get previous form values
    form_values = {}
    for f in features:
        form_values[f] = request.args.get(f)

    return render_template(
        "details.html",
        probability=probability,
        risk_level=risk_level,
        recommendation=recommendation,
        explanation=explanation,
        form_values=form_values
    )

if __name__ == "__main__":
    app.run(debug=True)
