// --- Computer Vision Integration Handlers ---

// Utility for handling file uploads and updating status
async function handleCvUpload(inputId, statusId, endpoint) {
    const input = document.getElementById(inputId);
    const status = document.getElementById(statusId);
    
    if (!input.files || input.files.length === 0) return;
    
    status.textContent = "⚙️ Analyzing image...";
    status.style.color = "var(--primary)";
    
    const formData = new FormData();
    formData.append('image', input.files[0]);
    
    try {
        const response = await fetch(endpoint, {
            method: 'POST',
            body: formData
        });
        
        const result = await response.json();
        
        if (response.ok && result.success) {
            status.textContent = "✅ Success: Fields auto-filled!";
            status.style.color = "var(--success)";
            
            // Auto-fill form fields
            if (endpoint === '/api/face') {
                if(result.age) document.getElementById('age').value = result.age;
                if(result.gender) document.getElementById('gender').value = result.gender;
                
                // Visual pop for auto-filled elements
                flashElement('age');
                flashElement('gender');
            } else if (endpoint === '/api/ocr') {
                const ex = result.extracted;
                if(ex) {
                    let filledAny = false;
                    ['ap_hi', 'ap_lo', 'cholesterol', 'gluc'].forEach(key => {
                        if (ex[key] !== undefined) {
                            document.getElementById(key).value = ex[key];
                            flashElement(key);
                            filledAny = true;
                        }
                    });
                    
                    if (!filledAny) {
                       status.textContent = "⚠️ Could not confidently read vitals from image.";
                       status.style.color = "var(--warning)";
                    }
                }
            }
        } else {
            status.textContent = `❌ Error: ${result.error || 'Analysis failed'}`;
            status.style.color = "var(--danger)";
        }
    } catch (e) {
        status.textContent = `❌ Network Error: ${e.message}`;
        status.style.color = "var(--danger)";
    }
}

// Visual feedback for updated inputs
function flashElement(elementId) {
    const el = document.getElementById(elementId);
    el.style.transition = 'box-shadow 0.3s ease, border-color 0.3s ease';
    el.style.boxShadow = '0 0 15px rgba(46, 160, 67, 0.6)';
    el.style.borderColor = 'var(--success)';
    
    setTimeout(() => {
        el.style.boxShadow = '';
        el.style.borderColor = '';
    }, 1500);
}

// Bind listeners
document.getElementById('face-upload').addEventListener('change', () => {
    handleCvUpload('face-upload', 'face-status', '/api/face');
});

document.getElementById('ocr-upload').addEventListener('change', () => {
    handleCvUpload('ocr-upload', 'ocr-status', '/api/ocr');
});

// --- Main Prediction Form Handler ---
document.getElementById('prediction-form').addEventListener('submit', async function(e) {
    e.preventDefault();
    
    // UI elements
    const submitBtn = document.getElementById('submit-btn');
    const btnText = submitBtn.querySelector('span');
    const btnSpinner = document.getElementById('btn-spinner');
    const resultsPanel = document.getElementById('results-panel');
    const riskFill = document.getElementById('risk-fill');
    const riskText = document.getElementById('risk-text');
    
    // Basic validation
    const ap_hi = parseInt(document.getElementById('ap_hi').value);
    const ap_lo = parseInt(document.getElementById('ap_lo').value);
    if(ap_hi <= ap_lo) {
        alert("Systolic BP (ap_hi) must be strictly greater than Diastolic BP (ap_lo).");
        return;
    }

    // Set loading state
    btnText.style.display = 'none';
    btnSpinner.style.display = 'block';
    submitBtn.disabled = true;
    resultsPanel.classList.add('hidden');
    riskFill.style.width = '0%'; // reset bar

    // Collect data
    const formData = new FormData(e.target);
    const payload = {};
    for (const [key, value] of formData.entries()) {
        payload[key] = parseFloat(value);
    }

    try {
        const response = await fetch('/api/predict', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify(payload)
        });

        const result = await response.json();

        if (response.ok) {
            // Display risk
            const prob = (result.probability * 100).toFixed(1);
            
            // Re-flow DOM to reset animation purely for visual pop
            resultsPanel.classList.remove('hidden');
            setTimeout(() => {
                riskFill.style.width = prob + '%';
                
                if (prob < 40) {
                    riskFill.style.background = 'var(--success)';
                    riskText.style.color = 'var(--success)';
                    riskText.textContent = `${prob}% Low Risk`;
                } else if (prob < 60) {
                    riskFill.style.background = 'var(--warning)';
                    riskText.style.color = 'var(--warning)';
                    riskText.textContent = `${prob}% Moderate Risk`;
                } else {
                    riskFill.style.background = 'var(--danger)';
                    riskText.style.color = 'var(--danger)';
                    riskText.textContent = `${prob}% High Risk`;
                }
            }, 150); // slight delay allowing display block paint first
            
        } else {
            alert('Error: ' + result.error);
        }
    } catch (err) {
        alert('Server connection failed: ' + err.message);
    } finally {
        // Reset loading state
        btnText.style.display = 'block';
        btnSpinner.style.display = 'none';
        submitBtn.disabled = false;
    }
});
