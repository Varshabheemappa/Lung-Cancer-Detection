# 🫁 AI Lung Cancer Detection System

A state-of-the-art deep learning application for early lung cancer detection using chest CT scans, powered by ResNet50 architecture.

## ✨ Features

- **🤖 AI-Powered Analysis**: Advanced ResNet50 deep learning model trained on thousands of CT scans
- **👁️ Visual Explanations**: Grad-CAM heatmaps show exactly what the AI focuses on
- **📱 Modern UI**: Beautiful, responsive web interface with drag-and-drop functionality
- **🔒 Privacy-First**: Images are processed locally and not stored
- **📊 Detailed Results**: Comprehensive probability analysis and confidence scores
- **⚡ Real-time Processing**: Fast predictions with visual feedback

## 🚀 Quick Start

### Option 1: Double-click to run (Windows)
1. Double-click `run.bat`
2. Wait for the model to load (may take 30-60 seconds)
3. Open your browser and go to: `http://127.0.0.1:7860`

### Option 2: Manual setup
1. **Activate virtual environment**:
   ```bash
   
   ```

2. **Run the application**:
   ```bash
   python app.py
   ```

3. **Open your browser** and navigate to: `http://127.0.0.1:7860`

## 📋 Requirements

- **Python**: 3.9 or 3.10
- **Operating System**: Windows 10/11
- **RAM**: Minimum 8GB (16GB recommended)
- **Storage**: 2GB free space

## 🎯 How to Use

1. **Upload Image**: Drag and drop or click to select a chest CT scan
2. **Analyze**: Click "Analyze CT Scan" to process the image
3. **View Results**: See the AI prediction, confidence score, and visual explanations
4. **Understand**: Review the detailed analysis and probability breakdown

## 🔬 Detection Classes

The AI model can detect three types of lung conditions:

- **🟢 Normal**: Healthy lung tissue with no abnormalities
- **🟡 Benign**: Non-cancerous growths or lesions
- **🔴 Malignant**: Cancerous tumors requiring medical attention

## 🛠️ Technical Details

- **Model**: ResNet50 with transfer learning
- **Framework**: TensorFlow 2.13
- **Backend**: Flask web framework
- **Frontend**: Modern HTML5/CSS3/JavaScript
- **Explanations**: Grad-CAM visualization
- **Image Processing**: PIL/Pillow for image manipulation

## 📁 Project Structure

```
Lung cancer backend/
├── app.py                 # Main Flask application
├── run.bat               # Windows startup script
├── requirements.txt      # Python dependencies
├── models/              # Trained AI models
│   └── resnet50_lung/
├── templates/           # HTML templates
│   ├── index.html      # Upload page
│   ├── result.html     # Results page
│   └── error.html      # Error page
├── web_uploads/        # Temporary uploaded images
├── web_explanations/   # Generated Grad-CAM images
└── data/              # Training and test datasets
```

## ⚠️ Important Notes

- **Medical Disclaimer**: This tool is for research and educational purposes only. Always consult with qualified medical professionals for actual diagnosis.
- **Model Limitations**: The AI model is trained on specific datasets and may not be accurate for all types of images.
- **File Size**: Maximum upload size is 10MB per image.
- **Supported Formats**: JPG, PNG, BMP, TIFF

## 🔧 Troubleshooting

### Common Issues:

1. **"Model loading takes too long"**
   - This is normal for the first run. The ResNet50 model is large (~100MB)
   - Subsequent runs will be faster

2. **"Cannot connect to server"**
   - Make sure no other application is using port 7860
   - Check if Windows Firewall is blocking the connection

3. **"Invalid file type"**
   - Ensure you're uploading image files (JPG, PNG, BMP, TIFF)
   - Check file extension is correct

4. **"File too large"**
   - Compress your image or use a smaller file
   - Maximum size is 10MB

## 📞 Support

If you encounter any issues:
1. Check the troubleshooting section above
2. Ensure all dependencies are installed correctly
3. Verify your Python version (3.9 or 3.10)

## 🎉 Enjoy Using the AI Lung Cancer Detection System!

This application represents the cutting edge of medical AI technology, providing both accurate predictions and transparent explanations of its decision-making process.


.\.venv\Scripts\Activate.ps1