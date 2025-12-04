#!/usr/bin/env python3
"""
evaluate.py
Usage:
  python evaluate.py --model_dir models/resnet50_lung --data_dir data/processed --img_size 224 --batch_size 32 --out_dir eval
Outputs:
  - Prints accuracy/precision/recall/F1 per class and overall
  - Saves confusion matrix plot to <out_dir>/confusion_matrix.png
  - Saves classification report to <out_dir>/classification_report.txt
"""
import os, argparse, json
from pathlib import Path
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt


def load_model(model_dir: str):
    p = Path(model_dir)
    if (p / 'resnet_saved').exists():
        return tf.keras.models.load_model(str(p / 'resnet_saved'))
    if (p / 'best_model_ft.h5').exists():
        return tf.keras.models.load_model(str(p / 'best_model_ft.h5'))
    if (p / 'best_model.h5').exists():
        return tf.keras.models.load_model(str(p / 'best_model.h5'))
    if (p / 'resnet_finetuned.h5').exists():
        return tf.keras.models.load_model(str(p / 'resnet_finetuned.h5'))
    if (p / 'resnet_last.h5').exists():
        return tf.keras.models.load_model(str(p / 'resnet_last.h5'))
    raise FileNotFoundError(f"No model found in {model_dir}")


def plot_confusion_matrix(cm: np.ndarray, class_names, out_path: str):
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model_dir', default='models/resnet50_lung')
    ap.add_argument('--data_dir', default='data/processed')
    ap.add_argument('--img_size', type=int, default=224)
    ap.add_argument('--batch_size', type=int, default=32)
    ap.add_argument('--out_dir', default='eval')
    args = ap.parse_args()

    test_dir = os.path.join(args.data_dir, 'test')
    if not os.path.isdir(test_dir):
        raise FileNotFoundError('Test directory not found: ' + test_dir)

    print('Loading model from', args.model_dir)
    model = load_model(args.model_dir)

    print('Loading test dataset...')
    test_ds = tf.keras.preprocessing.image_dataset_from_directory(
        test_dir, image_size=(args.img_size, args.img_size), batch_size=args.batch_size, shuffle=False
    )

    class_names = list(test_ds.class_names)
    print('Classes:', class_names)

    print('Collecting test images and labels...')
    images, labels = [], []
    for x, y in test_ds:
        images.append(x.numpy())
        labels.append(y.numpy())
    X = np.concatenate(images, axis=0)
    y_true = np.concatenate(labels, axis=0)

    print('Running predictions...')
    preds = model.predict(X, batch_size=args.batch_size)
    y_pred = np.argmax(preds, axis=1)

    print('Computing metrics...')
    report = classification_report(y_true, y_pred, target_names=class_names, digits=4)
    print(report)

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, 'classification_report.txt'), 'w') as f:
        f.write(report)

    cm = confusion_matrix(y_true, y_pred)
    plot_confusion_matrix(cm, class_names, os.path.join(args.out_dir, 'confusion_matrix.png'))
    print('Saved confusion matrix to', os.path.join(args.out_dir, 'confusion_matrix.png'))

    # Optionally save raw predictions for further analysis
    np.save(os.path.join(args.out_dir, 'y_true.npy'), y_true)
    np.save(os.path.join(args.out_dir, 'y_pred.npy'), y_pred)
    np.save(os.path.join(args.out_dir, 'probs.npy'), preds)
    print('Saved raw arrays to', args.out_dir)

if __name__ == '__main__':
    main()
