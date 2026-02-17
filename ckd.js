document.getElementById("ckdForm").addEventListener("submit", function (event) {

    event.preventDefault();  
  const resultBox = document.getElementById("resultBox");

    const data = {
        age: parseFloat(document.getElementById("age").value),
        bp: parseFloat(document.getElementById("bp").value),
        sugar: parseFloat(document.getElementById("sugar").value),
        glucose: parseFloat(document.getElementById("glucose").value),
        urea: parseFloat(document.getElementById("urea").value),
        hb: parseFloat(document.getElementById("hb").value),
        creatinine: parseFloat(document.getElementById("creatinine").value),
        albumin: parseFloat(document.getElementById("albumin").value),
        sodium: parseFloat(document.getElementById("sodium").value),
        potassium: parseFloat(document.getElementById("potassium").value),
        rbc: parseFloat(document.getElementById("rbc").value),
        wbc: parseFloat(document.getElementById("wbc").value),

        anemia: document.getElementById("anemia").checked ? 1 : 0,
        diabetes: document.getElementById("diabetes").checked ? 1 : 0,
        hypertension: document.getElementById("hypertension").checked ? 1 : 0
    };

    // Basic validation
    for (let key in data) {
        if (data[key] === "" || isNaN(data[key])) {
            resultBox.style.display = "block";
            resultBox.className = "result-box error";
            resultBox.innerHTML = "⚠ Please fill all fields correctly";
            return;
        }
    }

    // Send data to Flask backend
    fetch("/predict", {
        method: "POST",
        headers: {
            "Content-Type": "application/json"
        },
        body: JSON.stringify(data)
    })
    .then(response => response.json())
    .then(result => {
        resultBox.style.display = "block";
        resultBox.className = "result-box success";
        resultBox.innerHTML = "Prediction: " + result.prediction;
    })
    .catch(error => {
        resultBox.style.display = "block";
        resultBox.className = "result-box error";
        resultBox.innerHTML = "⚠ Error connecting to server";
        console.error(error);
    });

});
