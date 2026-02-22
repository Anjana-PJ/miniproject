
const form = document.getElementById('ckdForm');
const resultBox = document.getElementById('resultBox');

form.addEventListener('submit', function(e) {
  e.preventDefault();

  const formData = new FormData(form);

  fetch('/predict', {
    method: 'POST',
    body: formData
  })
  .then(res => res.json())
  .then(data => {
    if (data.error) {
      resultBox.innerHTML = `<p style="color:red;">${data.error}</p>`;
    } else {
      resultBox.innerHTML = `
        <p><strong>Prediction:</strong> ${data.risk_level}</p>
        <p><strong>Risk %:</strong> ${data.risk_percentage}%</p>
      `;
    }
  })
  .catch(err => {
    resultBox.innerHTML = `<p style="color:red;">Error: ${err}</p>`;
  });
});
