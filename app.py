from flask import Flask, render_template, request
import pickle
import numpy as np
import shap

app = Flask(__name__)

# -------------------------------------------
# Load models
# -------------------------------------------
model    = pickle.load(open("model/CKD_model.pkl", "rb"))  # calibrated — for probability
rf_model = pickle.load(open("model/rf_model.pkl",  "rb"))  # raw RF     — for SHAP
imputer  = pickle.load(open("model/imputer.pkl",   "rb"))  # imputer    — for missing values

# SHAP explainer — built once at startup for efficiency
explainer = shap.TreeExplainer(rf_model)

features = [
    "age", "bp", "al", "su", "bgr",
    "bu", "sc", "sod", "pot",
    "hemo", "pcv", "wbcc", "rbcc"
]

feature_labels = {
    "age":  "Age",
    "bp":   "Blood Pressure",
    "al":   "Albumin",
    "su":   "Sugar",
    "bgr":  "Blood Glucose",
    "bu":   "Blood Urea",
    "sc":   "Serum Creatinine",
    "sod":  "Sodium",
    "pot":  "Potassium",
    "hemo": "Hemoglobin",
    "pcv":  "Packed Cell Volume",
    "wbcc": "WBC Count",
    "rbcc": "RBC Count"
}

# -------------------------------------------
# Home route
# -------------------------------------------
@app.route("/")
def home():
    form_values = {f: request.args.get(f) for f in features}
    return render_template("index.html", form_values=form_values)


# -------------------------------------------
# Predict route
# -------------------------------------------
@app.route("/predict", methods=["POST"])
def predict():
    try:
        # --- Parse inputs ---
        input_values = []
        for f in features:
            value = request.form.get(f)
            input_values.append(float(value))

        final_input = np.array([input_values])
        final_input_imputed = imputer.transform(final_input)

        # --- Prediction ---
        pred        = model.predict(final_input_imputed)[0]
        prob        = model.predict_proba(final_input_imputed)[0][1]
        probability = round(prob * 100, 2)

        # --- Result label ---
        if pred == 1:
            result = "Chronic Kidney Disease Detected"
        else:
            result = "No Chronic Kidney Disease Detected"

        # --- Risk level & recommendation ---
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

        # --- SHAP Explainability ---
        shap_values  = explainer.shap_values(final_input_imputed)

        # shap_values shape: [class_0, class_1] — we use class_1 (CKD)
        shap_ckd     = shap_values[1][0]  # SHAP values for CKD class, first sample

        # Pair each feature with its SHAP value and sort by absolute impact
        shap_pairs   = list(zip(features, shap_ckd))
        shap_sorted  = sorted(shap_pairs, key=lambda x: abs(x[1]), reverse=True)

        # Build human-readable explanation from top 5 features
        insights = []
        for feat, val in shap_sorted[:5]:
            label     = feature_labels[feat]
            direction = "increased" if val > 0 else "reduced"
            impact    = round(abs(val) * 100, 1)
            insights.append(
                f"{label} {direction} CKD risk by {impact}%."
            )

        explanation = " ".join(insights)

        # Also pass SHAP data for bar chart in details page
        shap_labels  = [feature_labels[f] for f, _ in shap_sorted[:8]]
        shap_impacts = [round(v * 100, 2) for _, v in shap_sorted[:8]]

        return render_template(
            "index.html",
            prediction_text=result,
            probability=probability,
            risk_level=risk_level,
            recommendation=recommendation,
            explanation=explanation,
            shap_labels=shap_labels,
            shap_impacts=shap_impacts,
            form_values=request.form
        )

    except Exception as e:
        print("Prediction error:", e)
        return render_template("index.html", prediction_text="Error occurred during prediction")


# -------------------------------------------
# Details route
# -------------------------------------------
@app.route("/details")
def details():
    probability  = request.args.get("probability")
    risk_level   = request.args.get("risk_level")
    recommendation = request.args.get("recommendation")
    explanation  = request.args.get("explanation")

    # SHAP chart data passed via query params
    shap_labels  = request.args.getlist("shap_labels")
    shap_impacts = request.args.getlist("shap_impacts")

    form_values = {f: request.args.get(f) for f in features}

    return render_template(
        "details.html",
        probability=probability,
        risk_level=risk_level,
        recommendation=recommendation,
        explanation=explanation,
        shap_labels=shap_labels,
        shap_impacts=shap_impacts,
        form_values=form_values
    )


if __name__ == "__main__":
    app.run(debug=True)
