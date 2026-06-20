const fileInput = document.getElementById('fileInput');
const uploadBtn = document.getElementById('uploadBtn');
const cameraBtn = document.getElementById('cameraBtn');
const captureBtn = document.getElementById('captureBtn');
const closeCameraBtn = document.getElementById('closeCameraBtn');
const previewImg = document.getElementById('preview');
const video = document.getElementById('video');
const canvas = document.getElementById('canvas');
const placeholder = document.getElementById('placeholder');
const resultDiv = document.getElementById('result');
const emotionSpan = document.getElementById('emotion');
const confidenceSpan = document.getElementById('confidence');
const detailsDiv = document.getElementById('details');

let currentImageFile = null;
let mediaStream = null;

// Display image from file
function displayImage(file) {
    const reader = new FileReader();
    reader.onload = (e) => {
        previewImg.src = e.target.result;
        previewImg.style.display = 'block';
        video.style.display = 'none';
        placeholder.style.display = 'none';
    };
    reader.readAsDataURL(file);
    currentImageFile = file;
}

// Send prediction to backend
async function sendPrediction(file) {
    const formData = new FormData();
    formData.append('image', file);

    emotionSpan.textContent = 'Analyzing...';
    confidenceSpan.textContent = '';
    detailsDiv.innerHTML = '';
    resultDiv.style.display = 'block';

    try {
        const response = await fetch('/predict', {
            method: 'POST',
            body: formData
        });
        const data = await response.json();

        if (response.ok) {
            emotionSpan.textContent = data.emotion.toUpperCase();
            confidenceSpan.textContent = `Confidence: ${data.confidence}%`;
            let detailsHtml = '<strong>Probabilities:</strong><ul>';
            for (const [emotion, prob] of Object.entries(data.probabilities)) {
                detailsHtml += `<li>${emotion}: ${prob}%</li>`;
            }
            detailsHtml += '</ul>';
            detailsDiv.innerHTML = detailsHtml;
        } else {
            emotionSpan.textContent = 'Error';
            confidenceSpan.textContent = data.error || 'Prediction failed';
        }
    } catch (err) {
        emotionSpan.textContent = 'Error';
        confidenceSpan.textContent = 'Could not reach server';
    }
}

// Open camera
async function openCamera() {
    try {
        mediaStream = await navigator.mediaDevices.getUserMedia({ video: true });
        video.srcObject = mediaStream;
        video.style.display = 'block';
        previewImg.style.display = 'none';
        placeholder.style.display = 'none';
        cameraBtn.style.display = 'none';
        captureBtn.style.display = 'inline-block';
        closeCameraBtn.style.display = 'inline-block';
    } catch (err) {
        alert('Could not access camera. Please ensure you have granted permission.');
        console.error(err);
    }
}

// Close camera
function closeCamera() {
    if (mediaStream) {
        mediaStream.getTracks().forEach(track => track.stop());
        mediaStream = null;
    }
    video.srcObject = null;
    video.style.display = 'none';
    cameraBtn.style.display = 'inline-block';
    captureBtn.style.display = 'none';
    closeCameraBtn.style.display = 'none';
    // Show placeholder if no image selected
    if (!currentImageFile && !previewImg.src) {
        placeholder.style.display = 'block';
    } else if (currentImageFile || previewImg.src) {
        // Keep the last image shown
    } else {
        placeholder.style.display = 'block';
    }
}

// Capture photo from video stream
function capturePhoto() {
    const context = canvas.getContext('2d');
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    context.drawImage(video, 0, 0, canvas.width, canvas.height);
    
    // Convert canvas to blob/file
    canvas.toBlob((blob) => {
        const file = new File([blob], 'camera-capture.jpg', { type: 'image/jpeg' });
        currentImageFile = file;
        // Display captured image
        const url = URL.createObjectURL(blob);
        previewImg.src = url;
        previewImg.style.display = 'block';
        video.style.display = 'none';
        placeholder.style.display = 'none';
        // Close camera after capture
        closeCamera();
        // Optionally auto-predict
        sendPrediction(file);
    }, 'image/jpeg', 0.9);
}

// Upload button logic
uploadBtn.addEventListener('click', () => {
    if (!currentImageFile) {
        alert('Please select or capture an image first');
        return;
    }
    sendPrediction(currentImageFile);
});

// File input change
fileInput.addEventListener('change', (e) => {
    if (e.target.files && e.target.files[0]) {
        displayImage(e.target.files[0]);
        // If camera is open, close it
        if (mediaStream) closeCamera();
    }
});

// Camera button
cameraBtn.addEventListener('click', openCamera);

// Capture button
captureBtn.addEventListener('click', capturePhoto);

// Close camera button
closeCameraBtn.addEventListener('click', closeCamera);