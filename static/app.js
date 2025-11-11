document.addEventListener("DOMContentLoaded", () => {
  const form = document.getElementById("predict-form");
  const resultDiv = document.getElementById("result");
  const clearBtn = document.getElementById("clear-btn");

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    resultDiv.classList.remove("hidden");
    resultDiv.textContent = "Predicting…";

    // collect input values
    const formData = new FormData(form);
    const payload = {};
    for (const [k, v] of formData.entries()) {
      payload[k] = v;
    }

    try {
      const res = await fetch("/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
      });
      const data = await res.json();
      if (!res.ok) {
        resultDiv.textContent = "Error: " + (data.error || "Unknown error");
        resultDiv.style.background = "#fff3f3";
        resultDiv.style.border = "1px solid #f3c2c2";
      } else {
        resultDiv.innerHTML = `
          Predicted Cluster: <span style="font-weight:800">${data.cluster}</span><br>
          Persona: <span style="font-weight:800">${data.persona}</span>
        `;
        resultDiv.style.background = "#f1fcf8";
        resultDiv.style.border = "1px solid #d0f1df";
      }
    } catch (err) {
      resultDiv.textContent = "Request failed: " + err;
      resultDiv.style.background = "#fff3f3";
    }
  });

  clearBtn.addEventListener("click", () => {
    form.reset();
    resultDiv.classList.add("hidden");
  });
});
