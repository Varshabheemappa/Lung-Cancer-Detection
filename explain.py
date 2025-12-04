#!/usr/bin/env python3
"""
explain.py
Usage:
  python explain.py --model_dir models/resnet50_lung --data_dir data/processed --num_images 6 --bg_size 30
"""
import os, argparse, numpy as np, shutil
import tensorflow as tf
import matplotlib.pyplot as plt
from pathlib import Path
# 'shap' is imported only when needed to avoid requiring it at top-level; import happens inside main()

def load_model(model_dir):
    # try SavedModel first then h5
    p = Path(model_dir)
    if (p / 'resnet_saved').exists():
        return tf.keras.models.load_model(str(p / 'resnet_saved'))
    elif (p / 'best_model.h5').exists():
        return tf.keras.models.load_model(str(p / 'best_model.h5'))
    elif (p / 'resnet_last.h5').exists():
        return tf.keras.models.load_model(str(p / 'resnet_last.h5'))
    else:
        raise FileNotFoundError("No model found in " + model_dir)

def get_numpy_from_dataset(ds, max_items=200):
    imgs = []
    labels = []
    for batch_x, batch_y in ds:
        for i in range(batch_x.shape[0]):
            imgs.append(batch_x[i].numpy())
            labels.append(int(batch_y[i].numpy()))
            if len(imgs) >= max_items:
                return np.stack(imgs), np.array(labels)
    return np.stack(imgs), np.array(labels)

def save_overlay(img, shap_map, out_path, cmap='seismic'):
    # img: HxWx3 uint8 or float
    # shap_map: HxWx3 float (or single channel)
    plt.figure(figsize=(6,6))
    plt.imshow(img.astype('uint8'))
    # use alpha to overlay shap
    plt.imshow(shap_map, cmap=cmap, alpha=0.6, vmin=-np.max(np.abs(shap_map)), vmax=np.max(np.abs(shap_map)))
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches='tight', pad_inches=0)
    plt.close()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model_dir', default='models/resnet50_lung')
    ap.add_argument('--data_dir', default='data/processed')
    ap.add_argument('--num_images', type=int, default=6)
    ap.add_argument('--bg_size', type=int, default=30)
    ap.add_argument('--out_dir', default='explanations')
    args = ap.parse_args()

    model = load_model(args.model_dir)
    print("Loaded model:", model)
    # pick dataset
    test_dir = os.path.join(args.data_dir, 'test')
    train_dir = os.path.join(args.data_dir, 'train')
    if not os.path.isdir(test_dir):
        raise FileNotFoundError("test dir not found: " + test_dir)

    IMG_SIZE = model.input_shape[1] or 224

    test_ds = tf.keras.preprocessing.image_dataset_from_directory(test_dir, image_size=(IMG_SIZE,IMG_SIZE), batch_size=32, shuffle=False)
    train_ds = tf.keras.preprocessing.image_dataset_from_directory(train_dir, image_size=(IMG_SIZE,IMG_SIZE), batch_size=32, shuffle=True)

    X_test, y_test = get_numpy_from_dataset(test_ds, max_items=args.num_images)
    X_bg, _ = get_numpy_from_dataset(train_ds, max_items=args.bg_size)

    print("Test shapes:", X_test.shape, "Background:", X_bg.shape)

    # DeepExplainer can be heavy. Use small background
    try:
        # import shap only when needed to avoid hard dependency at module import time
        try:
            import shap
        except Exception:
            shap = None
            print("shap package not available; DeepExplainer will be skipped and fallback used.")
        if shap is None:
            raise ImportError("shap not installed")
        print("Creating DeepExplainer ...")
        explainer = shap.DeepExplainer(model, X_bg.astype(np.float32))
        print("Computing shap values ...")
        shap_values = explainer.shap_values(X_test.astype(np.float32))
        # shap_values is a list of arrays per class (num_classes x samples x H x W x C)
        os.makedirs(args.out_dir, exist_ok=True)
        # We will save per-sample overlay for the predicted class
        preds = model.predict(X_test)
        pred_classes = np.argmax(preds, axis=1)
        for i in range(X_test.shape[0]):
            predc = pred_classes[i]
            # shap_values[predc] shape: (samples, H, W, C)
            shap_map = shap_values[predc][i]
            out_path = os.path.join(args.out_dir, f"explanation_{i}_pred{predc}.png")
            save_overlay(X_test[i], np.mean(shap_map, axis=2), out_path)
            print("Saved", out_path)
        print("All explanations saved in", args.out_dir)
    except Exception as e:
        print("DeepExplainer failed or ran out of memory:", str(e))
        print("Fallback: computing Grad-CAM style heatmaps as an alternative.")
        # Grad-CAM fallback
        gradcam_out = os.path.join(args.out_dir, 'gradcam')
        os.makedirs(gradcam_out, exist_ok=True)
        # Find last conv layer recursively (handles nested models like ResNet50 base)
        def find_last_conv(layer):
            last = None
            if isinstance(layer, tf.keras.layers.Conv2D):
                last = layer
            if hasattr(layer, 'layers'):
                for sub in layer.layers:
                    cand = find_last_conv(sub)
                    if cand is not None:
                        last = cand
            return last

        last_conv_layer = None
        # search through top-level layers
        for lyr in reversed(model.layers):
            cand = find_last_conv(lyr)
            if cand is not None:
                last_conv_layer = cand
                break
        # Prefer well-known ResNet50 conv layer if available via nested base model
        base_nested = None
        for lyr in model.layers:
            if isinstance(lyr, tf.keras.Model) and ('resnet' in lyr.name.lower()):
                base_nested = lyr
                break
        target_tensor = None
        if base_nested is not None:
            try:
                target_tensor = base_nested.get_layer('conv5_block3_out').output
                last_conv_layer = base_nested.get_layer('conv5_block3_out')
            except Exception:
                pass

        if last_conv_layer is None and target_tensor is None:
            print("No conv layer found for gradcam.")
            return
        layer_name = last_conv_layer.name if last_conv_layer is not None else 'unknown'
        print("Using last conv layer:", layer_name)
        conv_output = target_tensor if target_tensor is not None else last_conv_layer.output
        grad_model = tf.keras.models.Model([model.input], [conv_output, model.output])
        for i in range(X_test.shape[0]):
            img = X_test[i:i+1]
            with tf.GradientTape() as tape:
                conv_outputs, predictions = grad_model(img)
                loss = predictions[:, np.argmax(predictions[0])]
            grads = tape.gradient(loss, conv_outputs)
            pooled_grads = tf.reduce_mean(grads, axis=(0,1,2))
            conv_outputs = conv_outputs[0]
            heatmap = tf.reduce_sum(tf.multiply(pooled_grads, conv_outputs), axis=-1)
            heatmap = tf.maximum(heatmap, 0) / (tf.reduce_max(heatmap) + 1e-8)
            heatmap = tf.image.resize(heatmap[..., tf.newaxis], (img.shape[1], img.shape[2])).numpy()
            heatmap = (heatmap.squeeze() * 255).astype('uint8')
            # convert heatmap to 3 channel colormap overlay
            cmap = plt.get_cmap('jet')
            rgba_img = cmap(heatmap / 255.0)
            rgb_heat = (rgba_img[:,:,:3] * 255).astype('uint8')
            out_path = os.path.join(gradcam_out, f"gradcam_{i}.png")
            save_overlay(X_test[i], rgb_heat, out_path)
            print("Saved gradcam", out_path)

if __name__ == '__main__':
    main()
