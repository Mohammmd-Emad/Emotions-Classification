const express = require('express');
const multer = require('multer');
const ort = require('onnxruntime-node');
const sharp = require('sharp');
const path = require('path');
const fs = require('fs');

const app = express();
const PORT = 3000;

// Middleware
app.use(express.json());
app.use(express.static('public')); // for frontend files

// Multer config for file upload
const upload = multer({ dest: 'uploads/' });

// Load ONNX model
let session = null;
async function loadModel() {
    const modelPath = path.join(__dirname, 'emotion_model.onnx');
    if (!fs.existsSync(modelPath)) {
        console.error('Model file not found! Please place emotion_model.onnx in the backend folder.');
        process.exit(1);
    }
    session = await ort.InferenceSession.create(modelPath);
    console.log('ONNX model loaded');
}
loadModel();

// Class names (must match training order: anger, disgust, fear, happy, pain, sad)
const classNames = ['anger', 'disgust', 'fear', 'happy', 'pain', 'sad'];

// Preprocess image: resize to 224x224, normalize, convert to tensor [1,3,224,224]
async function preprocessImage(imagePath) {
    const imageBuffer = await sharp(imagePath)
        .resize(224, 224)
        .removeAlpha()
        .raw()
        .toBuffer();

    // Convert to float array and normalize (ImageNet stats)
    const pixels = new Float32Array(224 * 224 * 3);
    for (let i = 0; i < 224 * 224; i++) {
        const r = imageBuffer[i * 3] / 255.0;
        const g = imageBuffer[i * 3 + 1] / 255.0;
        const b = imageBuffer[i * 3 + 2] / 255.0;
        pixels[i * 3] = (r - 0.485) / 0.229;
        pixels[i * 3 + 1] = (g - 0.456) / 0.224;
        pixels[i * 3 + 2] = (b - 0.406) / 0.225;
    }

    // Create tensor shape [1,3,224,224] (NCHW)
    const tensor = new ort.Tensor('float32', pixels, [1, 3, 224, 224]);
    return tensor;
}

// Prediction endpoint
app.post('/predict', upload.single('image'), async (req, res) => {
    if (!req.file) {
        return res.status(400).json({ error: 'No image file uploaded' });
    }

    try {
        const tensor = await preprocessImage(req.file.path);
        const feeds = { input: tensor };
        const results = await session.run(feeds);
        const output = results.output.data; // shape [1,6]

        // Apply softmax
        const logits = Array.from(output);
        const maxLogit = Math.max(...logits);
        const exp = logits.map(x => Math.exp(x - maxLogit));
        const sumExp = exp.reduce((a, b) => a + b, 0);
        const probabilities = exp.map(x => x / sumExp);

        const predictedIndex = probabilities.indexOf(Math.max(...probabilities));
        const emotion = classNames[predictedIndex];
        const confidence = probabilities[predictedIndex];

        // Clean up uploaded file
        fs.unlinkSync(req.file.path);

        res.json({
            emotion: emotion,
            confidence: (confidence * 100).toFixed(2),
            probabilities: classNames.reduce((obj, cls, idx) => {
                obj[cls] = (probabilities[idx] * 100).toFixed(2);
                return obj;
            }, {})
        });
    } catch (err) {
        console.error(err);
        // Clean up if error
        if (req.file) fs.unlinkSync(req.file.path);
        res.status(500).json({ error: 'Prediction failed' });
    }
});

app.listen(PORT, () => {
    console.log(`Server running on http://localhost:${PORT}`);
});