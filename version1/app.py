from flask import Flask, render_template, request
import numpy as np
import joblib

app = Flask(__name__)

# =========================
# LOAD MODEL + COLUMN ORDER
# =========================
model = joblib.load("model.pkl")
columns = joblib.load("columns.pkl")

# =========================
# HOME PAGE
# =========================
@app.route("/")
def home():
    return render_template("index.html")


# =========================
# PREDICTION ROUTE
# =========================
@app.route("/predict", methods=["POST"])
def predict():

    try:
        # Collect values in SAME order as training
        values = [float(request.form[col]) for col in columns]

        # Convert to array
        arr = np.array(values).reshape(1, -1)

        # Prediction
        prediction = model.predict(arr)[0]

        # Probability
        prob = model.predict_proba(arr)[0][1] * 100

        # Result Logic
        if prediction == 0:
            result = "CKD PRESENT"
            message = (
                "High risk detected. Please consult a nephrologist immediately. "
                "Maintain low salt diet, monitor BP, and perform kidney tests."
            )
        else:
            result = "CKD NOT PRESENT"
            message = (
                "Kidney condition appears normal. Maintain hydration, "
                "healthy diet, and routine medical checkups."
            )

        return render_template(
            "result.html",
            prediction=result,
            risk=round(prob, 2),
            message=message
        )

    except Exception as e:
        return f"Error occurred: {e}"


# =========================
# RUN SERVER
# =========================
if __name__ == "__main__":
    app.run(debug=True)
