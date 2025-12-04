#!/usr/bin/env python3
import os
from pathlib import Path
from datetime import datetime
from typing import Tuple

import numpy as np
from PIL import Image
import tensorflow as tf
from flask import Flask, render_template, request, redirect, url_for, send_from_directory
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt

MODEL_DIR = 'models/resnet50_lung'
UPLOAD_DIR = 'web_uploads'
EXPLAIN_DIR = 'web_explanations'
IMG_SIZE = 224
EVAL_DIR = 'eval'

app = Flask(__name__)
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(EXPLAIN_DIR, exist_ok=True)
os.makedirs(EVAL_DIR, exist_ok=True)

# Load model once at startup
from explain import load_model  # reuse helper
model = load_model(MODEL_DIR)

# Get class names from meta if available
meta_path = Path(MODEL_DIR) / 'meta.json'
if meta_path.exists():
    import json
    with open(meta_path, 'r') as f:
        meta = json.load(f)
    CLASS_NAMES = meta.get('class_names', ['benign','malignant','normal'])
else:
    CLASS_NAMES = ['benign','malignant','normal']


def preprocess_image(p: str) -> np.ndarray:
    img = Image.open(p).convert('RGB').resize((IMG_SIZE, IMG_SIZE))
    arr = np.array(img).astype('float32')
    return arr


def _build_grad_model():
    # Use tensor feeding GlobalAveragePooling2D to stay connected to model.input
    conv_features_tensor = None
    for lyr in model.layers:
        if isinstance(lyr, tf.keras.layers.GlobalAveragePooling2D):
            conv_features_tensor = lyr.input
            break
    if conv_features_tensor is None:
        # Fallback to last Conv2D
        last_conv = None
        for lyr in reversed(model.layers):
            if isinstance(lyr, tf.keras.layers.Conv2D):
                last_conv = lyr
                break
        conv_features_tensor = last_conv.output if last_conv is not None else None
    if conv_features_tensor is None:
        return None
    return tf.keras.models.Model([model.input], [conv_features_tensor, model.output])


def compute_gradcam(img_np: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Use the feature map tensor right before GlobalAveragePooling2D, which
    # is connected to model.input even when the base model is nested.
    grad_model = _build_grad_model()
    if grad_model is None:
        return img_np, None, None

    x = img_np[None, ...]
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(x)
        pred_index = tf.argmax(predictions[0])
        loss = predictions[:, pred_index]
    grads = tape.gradient(loss, conv_outputs)[0]
    conv_outputs = conv_outputs[0]
    weights = tf.reduce_mean(grads, axis=(0,1))
    cam = tf.reduce_sum(weights * conv_outputs, axis=-1)
    cam = tf.maximum(cam, 0)
    cam = cam / (tf.reduce_max(cam) + 1e-8)
    cam = tf.image.resize(cam[..., None], (IMG_SIZE, IMG_SIZE)).numpy().squeeze()

    # Overlay heatmap
    import matplotlib.pyplot as plt
    cmap = plt.get_cmap('jet')
    heat = (cmap(cam)[:,:,:3] * 255).astype('uint8')
    overlay = (0.4 * heat + 0.6 * img_np).clip(0,255).astype('uint8')
    return overlay, cam, predictions.numpy()[0]


def _plot_confusion_matrix(cm: np.ndarray, class_names, out_path: str):
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(xticks=np.arange(cm.shape[1]), yticks=np.arange(cm.shape[0]),
           xticklabels=class_names, yticklabels=class_names,
           ylabel='True label', xlabel='Predicted label', title='Confusion Matrix')
    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], 'd'), ha='center', va='center',
                    color='white' if cm[i, j] > thresh else 'black')
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, bbox_inches='tight', dpi=150)
    plt.close(fig)


def generate_text_explanation(pred_label: str, probs: np.ndarray, cam: np.ndarray):
    messages = []
    confidence = float(np.max(probs))
    messages.append(f"Model confidence for {pred_label}: {confidence:.1%}.")
    # Heatmap coverage
    if cam is not None:
        coverage = float((cam > 0.6).mean())
        messages.append(f"Attention map highlights ~{coverage*100:.1f}% of the image (high-importance pixels).")
        # Center of mass
        yy, xx = np.mgrid[0:cam.shape[0], 0:cam.shape[1]]
        w = cam / (cam.sum() + 1e-8)
        cx = float((w * xx).sum()) / cam.shape[1]
        cy = float((w * yy).sum()) / cam.shape[0]
        horiz = 'right' if cx > 0.55 else ('left' if cx < 0.45 else 'central')
        vert = 'upper' if cy < 0.45 else ('lower' if cy > 0.55 else 'mid')
        messages.append(f"Most influential region is {vert}-{horiz} lung field (by Grad-CAM center-of-mass).")
    # Generic class rationale
    if pred_label == 'malignant':
        messages.append("Malignant predictions are typically driven by dense, irregular regions with strong edges.")
    elif pred_label == 'benign':
        messages.append("Benign predictions reflect localized, well‑defined areas with limited spread.")
    else:
        messages.append("Normal predictions reflect diffuse low-activation across lung parenchyma.")
    return messages


@app.route('/', methods=['GET'])
def index():
    return render_template('index.html', classes=CLASS_NAMES)


@app.route('/predict', methods=['POST'])
def predict():
    try:
        file = request.files.get('image')
        if not file or file.filename == '':
            return redirect(url_for('index'))

        # Validate file type
        allowed_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
        file_ext = Path(file.filename).suffix.lower()
        if file_ext not in allowed_extensions:
            return render_template('error.html', 
                                 error="Invalid file type. Please upload JPG, PNG, BMP, or TIFF images only.")

        # Validate file size (10MB limit)
        file.seek(0, 2)  # Seek to end
        file_size = file.tell()
        file.seek(0)  # Reset to beginning
        if file_size > 10 * 1024 * 1024:  # 10MB
            return render_template('error.html', 
                                 error="File too large. Please upload images smaller than 10MB.")

        ts = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        save_path = os.path.join(UPLOAD_DIR, f'{ts}_{file.filename}')
        file.save(save_path)

        # Validate image can be processed
        try:
            img_np = preprocess_image(save_path)
        except Exception as e:
            return render_template('error.html', 
                                 error="Invalid image file. Please ensure the file is a valid image.")

        # Make prediction
        preds = model.predict(img_np[None, ...], verbose=0)
        probs = preds[0].tolist()
        pred_idx = int(np.argmax(preds[0]))
        pred_label = CLASS_NAMES[pred_idx]

        # Generate explanation
        try:
            overlay, cam, prob_vec = compute_gradcam(img_np)
            explain_path = os.path.join(EXPLAIN_DIR, f'{Path(save_path).stem}_gradcam.png')
            Image.fromarray(overlay).save(explain_path)
            explanation = generate_text_explanation(pred_label, prob_vec, cam)
        except Exception as e:
            # Fallback if Grad-CAM fails
            explain_path = None
            explanation = [f"Model confidence for {pred_label}: {max(probs):.1%}.",
                          "Visual explanation could not be generated for this image."]

        return render_template('result.html',
                               image_path=url_for('uploaded_file', filename=os.path.basename(save_path)),
                               explain_path=url_for('explained_file', filename=os.path.basename(explain_path)) if explain_path else None,
                               pred_label=pred_label,
                               probs=list(zip(CLASS_NAMES, [round(float(p),4) for p in probs])),
                               explanation=explanation)
    
    except Exception as e:
        return render_template('error.html', 
                             error=f"An error occurred during processing: {str(e)}")


@app.route('/uploads/<path:filename>')
def uploaded_file(filename):
    return send_from_directory(UPLOAD_DIR, filename)


@app.route('/explanations/<path:filename>')
def explained_file(filename):
    return send_from_directory(EXPLAIN_DIR, filename)


@app.route('/eval/<path:filename>')
def eval_file(filename):
    return send_from_directory(EVAL_DIR, filename)


@app.route('/evaluate', methods=['GET'])
def evaluate_route():
    try:
        test_dir = os.path.join('data', 'processed', 'test')
        if not os.path.isdir(test_dir):
            return render_template('error.html', 
                                 error=f"Test directory not found: {test_dir}")

        ds = tf.keras.preprocessing.image_dataset_from_directory(
            test_dir, image_size=(IMG_SIZE, IMG_SIZE), batch_size=32, shuffle=False
        )
        class_names = list(ds.class_names)

        images, labels = [], []
        for x, y in ds:
            images.append(x.numpy())
            labels.append(y.numpy())
        X = np.concatenate(images, axis=0)
        y_true = np.concatenate(labels, axis=0)

        preds = model.predict(X, batch_size=32, verbose=0)
        y_pred = np.argmax(preds, axis=1)

        report = classification_report(y_true, y_pred, target_names=class_names, digits=4)

        cm = confusion_matrix(y_true, y_pred)
        cm_path = os.path.join(EVAL_DIR, 'confusion_matrix.png')
        _plot_confusion_matrix(cm, class_names, cm_path)

        # persist arrays for debugging
        np.save(os.path.join(EVAL_DIR, 'y_true.npy'), y_true)
        np.save(os.path.join(EVAL_DIR, 'y_pred.npy'), y_pred)
        np.save(os.path.join(EVAL_DIR, 'probs.npy'), preds)

        return render_template('evaluate.html',
                               classes=class_names,
                               report=report,
                               cm_image=url_for('eval_file', filename='confusion_matrix.png'))
    except Exception as e:
        return render_template('error.html', 
                             error=f"Evaluation failed: {str(e)}")

@app.route('/feedback', methods=['POST'])
def feedback():
    try:
        # Get form data
        name = request.form.get('name', '').strip()
        email = request.form.get('email', '').strip()
        rating = request.form.get('rating', '0')
        accuracy = request.form.get('accuracy', '')
        usefulness = request.form.get('usefulness', '')
        comments = request.form.get('comments', '').strip()
        
        # Validate required fields
        if not accuracy or not usefulness:
            return render_template('error.html', 
                                 error="Please fill in all required fields.")
        
        # Create feedback data
        feedback_data = {
            'timestamp': datetime.now().isoformat(),
            'name': name,
            'email': email,
            'rating': int(rating) if rating.isdigit() else 0,
            'accuracy': accuracy,
            'usefulness': usefulness,
            'comments': comments
        }
        
        # Save feedback to file (you can also save to database)
        feedback_file = 'feedback_data.json'
        feedback_list = []
        
        # Load existing feedback if file exists
        if os.path.exists(feedback_file):
            try:
                import json
                with open(feedback_file, 'r') as f:
                    feedback_list = json.load(f)
            except:
                feedback_list = []
        
        # Add new feedback
        feedback_list.append(feedback_data)
        
        # Save updated feedback
        import json
        with open(feedback_file, 'w') as f:
            json.dump(feedback_list, f, indent=2)
        
        # Return success response
        return render_template('feedback_success.html', 
                             feedback_data=feedback_data)
    
    except Exception as e:
        return render_template('error.html', 
                             error=f"An error occurred while submitting feedback: {str(e)}")


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=7860, debug=True)
