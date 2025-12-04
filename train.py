#!/usr/bin/env python3
"""
train.py
Usage:
  python train.py --data_dir data/processed --epochs 12 --batch_size 16
"""
import os, argparse, json
import tensorflow as tf
import numpy as np
from pathlib import Path
from tensorflow.keras import layers, models, callbacks
from sklearn.utils.class_weight import compute_class_weight

def get_class_counts(train_dir):
    classes = sorted([d.name for d in Path(train_dir).iterdir() if d.is_dir()])
    counts = {}
    for i,c in enumerate(classes):
        counts[c] = len(list(Path(train_dir, c).glob('*')))
    return classes, counts

def build_model(img_size=224, num_classes=3, dropout=0.5):
    base_model = tf.keras.applications.ResNet50(weights='imagenet', include_top=False,
                                                input_shape=(img_size, img_size, 3))
    base_model.trainable = False  # freeze for initial training
    inputs = layers.Input(shape=(img_size,img_size,3))
    x = layers.RandomFlip('horizontal')(inputs)
    x = layers.RandomRotation(0.05)(x)
    x = layers.RandomZoom(0.05)(x)
    x = tf.keras.applications.resnet.preprocess_input(x)  # use the correct preprocess
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    model = models.Model(inputs, outputs)
    return model, base_model

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_dir', default='data/processed', help='processed data dir with train/val/test subdirs')
    ap.add_argument('--img_size', type=int, default=224)
    ap.add_argument('--batch_size', type=int, default=16)
    ap.add_argument('--epochs', type=int, default=12)
    ap.add_argument('--model_dir', default='models/resnet50_lung')
    args = ap.parse_args()

    train_dir = os.path.join(args.data_dir, 'train')
    val_dir = os.path.join(args.data_dir, 'val')
    test_dir = os.path.join(args.data_dir, 'test')

    if not os.path.isdir(train_dir):
        raise FileNotFoundError("Train dir not found: " + train_dir)

    class_names, counts = get_class_counts(train_dir)
    num_classes = len(class_names)
    print("Class names:", class_names)
    print("Counts:", counts)

    train_ds = tf.keras.preprocessing.image_dataset_from_directory(
        train_dir, image_size=(args.img_size,args.img_size), batch_size=args.batch_size, label_mode='int', shuffle=True, seed=123
    )
    val_ds = tf.keras.preprocessing.image_dataset_from_directory(
        val_dir, image_size=(args.img_size,args.img_size), batch_size=args.batch_size, label_mode='int', shuffle=False
    )
    test_ds = None
    if os.path.isdir(test_dir):
        test_ds = tf.keras.preprocessing.image_dataset_from_directory(
            test_dir, image_size=(args.img_size,args.img_size), batch_size=args.batch_size, label_mode='int', shuffle=False
        )

    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.prefetch(AUTOTUNE)
    val_ds = val_ds.prefetch(AUTOTUNE)

    # compute class weights
    labels = []
    for _, batch_labels in train_ds:
        labels.extend(batch_labels.numpy().tolist())
    classes_array = np.unique(labels)
    cw = compute_class_weight('balanced', classes=classes_array, y=np.array(labels))
    class_weight = {int(c): float(w) for c,w in zip(classes_array, cw)}
    print("Class weight:", class_weight)

    # build model
    model, base_model = build_model(img_size=args.img_size, num_classes=num_classes, dropout=0.5)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
                  loss='sparse_categorical_crossentropy', metrics=['accuracy'])

    os.makedirs(args.model_dir, exist_ok=True)
    tb_log_dir = os.path.join(args.model_dir, 'logs')
    os.makedirs(tb_log_dir, exist_ok=True)
    checkpoint_cb = callbacks.ModelCheckpoint(os.path.join(args.model_dir, 'best_model.h5'),
                                              monitor='val_loss', save_best_only=True, verbose=1)
    tensorboard_cb = callbacks.TensorBoard(log_dir=tb_log_dir, histogram_freq=1)
    early_cb = callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
    reduce_cb = callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3)

    history = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, class_weight=class_weight,
                        callbacks=[checkpoint_cb, early_cb, reduce_cb, tensorboard_cb])

    # save architecture + weights
    model.save(os.path.join(args.model_dir, 'resnet_saved'))  # TF SavedModel
    model.save(os.path.join(args.model_dir, 'resnet_last.h5'))

    # Optional: fine-tune some top layers
    print("Starting fine-tuning: unfreezing top ResNet blocks.")
    base_model.trainable = True
    # freeze first N layers
    fine_tune_at = len(base_model.layers) - 50
    for layer in base_model.layers[:fine_tune_at]:
        layer.trainable = False
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-5),
                  loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    ft_history = model.fit(train_ds, validation_data=val_ds, epochs=5, class_weight=class_weight,
                           callbacks=[callbacks.ModelCheckpoint(os.path.join(args.model_dir, 'best_model_ft.h5'),
                                                               monitor='val_loss', save_best_only=True),
                                      callbacks.TensorBoard(log_dir=tb_log_dir, histogram_freq=1)])
    # Save final
    model.save(os.path.join(args.model_dir, 'resnet_finetuned.h5'))
    # dump metadata
    meta = {'class_names': class_names, 'counts': counts}
    with open(os.path.join(args.model_dir, 'meta.json'), 'w') as f:
        json.dump(meta, f, indent=2)
    print("Training complete. Models saved to", args.model_dir)

if __name__ == '__main__':
    main()

