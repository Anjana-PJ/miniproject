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
        if probability >= 50:
           risk_level = "High Risk"
           recommendation = (
        "High risk of Chronic Kidney Disease detected. "
        "Immediate consultation with a nephrologist is strongly advised. "
        "Avoid NSAIDs and nephrotoxic medications. Restrict protein, sodium, and potassium intake. "
        "Monitor blood pressure daily and maintain strict glycemic control if diabetic. "
        "Further tests recommended: GFR, kidney ultrasound, urine albumin-to-creatinine ratio."
    )
        elif probability >= 15:
           risk_level = "Moderate Risk"
           recommendation = (
        "Moderate risk detected. Kidney function should be closely monitored. "
        "Schedule a follow-up with your physician within 2–4 weeks. "
        "Reduce salt and processed food intake. Stay well-hydrated (2–3 litres/day). "
        "Manage underlying conditions such as diabetes or hypertension if present. "
        "Recommended tests: serum creatinine, urine routine, blood pressure monitoring."
    )
        else:
          risk_level = "Low Risk"
          recommendation = (
        "Low risk detected. Kidney function appears normal at this time. "
        "Maintain a balanced diet rich in fruits and vegetables. Stay physically active. "
        "Avoid excessive use of painkillers and over-the-counter medications. "
        "Stay hydrated and limit alcohol consumption. "
        "Routine health checkup recommended once every 6–12 months."
    )

        insights = []

        age = input_values[0]
        bp = input_values[1]
        al = input_values[2]
        su = input_values[3]
        bgr = input_values[4]
        bu = input_values[5]
        sc = input_values[6]
        sod = input_values[7]
        pot = input_values[8]
        hemo = input_values[9]
        pcv = input_values[10]
        wbcc = input_values[11]
        rbcc = input_values[12]

        if al > 0:
            insights.append(f"Albumin level of {al} indicates protein leakage — a key marker of kidney damage.")
        if sc > 1.2:
            insights.append(f"Serum creatinine of {sc} mg/dL is elevated, suggesting reduced kidney filtration.")
        if bu > 40:
           insights.append(f"Blood urea of {bu} mg/dL is above normal range, indicating impaired waste excretion.")
        if bgr > 140:
            insights.append(f"Blood glucose of {bgr} mg/dL is high — chronic hyperglycemia can damage kidney tissue.")
        if bp > 90:
            insights.append(f"Blood pressure of {bp} mmHg is elevated — hypertension is a leading cause of CKD.")
        if hemo < 12:
            insights.append(f"Hemoglobin of {hemo} g/dL is low — anemia is commonly associated with CKD.")
        if pcv < 36:
            insights.append(f"Packed cell volume of {pcv}% is below normal, consistent with CKD-related anemia.")
        if sod < 135:
            insights.append(f"Sodium of {sod} mEq/L is low — hyponatremia can indicate impaired kidney regulation.")
        if pot > 5.0:
                    insights.append(f"Potassium of {pot} mEq/L is elevated — hyperkalemia is a serious complication of CKD.")
        if wbcc > 11000:
            insights.append(f"WBC count of {wbcc} cells/cumm is high — may indicate infection stressing the kidneys.")
        if rbcc < 4.0:
            insights.append(f"RBC count of {rbcc} million/cmm is low — consistent with CKD-associated anemia.")
        
        if not insights:
            insights.append("All key kidney parameters are within acceptable ranges.")

        explanation = " ".join(insights)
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




