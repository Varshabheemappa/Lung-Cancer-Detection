#!/usr/bin/env python3
"""
prepare_data.py
Usage:
  python prepare_data.py --zip archive.zip --out_dir data/processed --val_ratio 0.10 --test_ratio 0.10
If --zip is omitted it will look for 'archive.zip' in cwd.
"""
import os, sys, zipfile, argparse, shutil, random
from pathlib import Path
from sklearn.model_selection import train_test_split

def find_dataset_root(extract_dir):
    # Try to find the folder that contains the class folders.
    for root, dirs, files in os.walk(extract_dir):
        low = root.lower()
        if "iq-othnccd" in low or "iq_oth_nccd" in low or "iq-oth_nccd" in low:
            return root
        # fallback: if the directory contains 'benign' 'malign' 'normal' subfolders
        subs = [d.lower() for d in dirs]
        if any('benign' in s for s in subs) and any('malign' in s or 'malignant' in s for s in subs):
            return root
    return None

def map_class_dirs(dataset_root):
    # Map found directories to standard class names. Search recursively to handle nested dataset folders.
    mapping = {}
    # First pass: immediate children
    for name in os.listdir(dataset_root):
        p = os.path.join(dataset_root, name)
        if not os.path.isdir(p):
            continue
        ln = name.lower()
        if ('benign' in ln) or ('bengin' in ln):
            mapping['benign'] = p
        elif 'malign' in ln:
            mapping['malignant'] = p
        elif 'normal' in ln:
            mapping['normal'] = p
    # If not all classes found, walk recursively and pick first matches
    if set(mapping.keys()) != {'benign', 'malignant', 'normal'}:
        for root, dirs, files in os.walk(dataset_root):
            for name in dirs:
                p = os.path.join(root, name)
                ln = name.lower()
                if (('benign' in ln) or ('bengin' in ln)) and 'benign' not in mapping:
                    mapping['benign'] = p
                elif ('malign' in ln) and 'malignant' not in mapping:
                    mapping['malignant'] = p
                elif ('normal' in ln) and 'normal' not in mapping:
                    mapping['normal'] = p
            if set(mapping.keys()) == {'benign', 'malignant', 'normal'}:
                break
    return mapping

def collect_image_paths(class_dirs):
    items = []
    for label, d in class_dirs.items():
        for root, _, files in os.walk(d):
            for f in files:
                if f.lower().endswith(('.png','.jpg','.jpeg')):
                    items.append((os.path.join(root,f), label))
    return items

def copy_split(items, out_dir, val_ratio, test_ratio, seed=42):
    random.seed(seed)
    X = [p for p,_ in items]
    y = [lbl for _,lbl in items]
    # First split train vs remainder
    train_x, rem_x, train_y, rem_y = train_test_split(X, y, test_size=(val_ratio+test_ratio), stratify=y, random_state=seed)
    # then split remainder into val and test (proportional)
    if val_ratio + test_ratio > 0:
        rel_val = val_ratio / (val_ratio + test_ratio)
        val_x, test_x, val_y, test_y = train_test_split(rem_x, rem_y, test_size=(1-rel_val), stratify=rem_y, random_state=seed)
    else:
        val_x, test_x, val_y, test_y = [], [], [], []

    splits = {'train': (train_x, train_y), 'val': (val_x, val_y), 'test': (test_x, test_y)}
    # ensure directories and copy
    for split_name, (paths, labels) in splits.items():
        for p, lbl in zip(paths, labels):
            tgt_dir = os.path.join(out_dir, split_name, lbl)
            os.makedirs(tgt_dir, exist_ok=True)
            shutil.copy2(p, os.path.join(tgt_dir, os.path.basename(p)))

    # print counts
    print("Counts:")
    for split_name in ['train','val','test']:
        d = os.path.join(out_dir, split_name)
        counts = {c: len(os.listdir(os.path.join(d,c))) if os.path.isdir(os.path.join(d,c)) else 0 for c in ['benign','malignant','normal']}
        print(f"  {split_name}: {counts}")
    return

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--zip', default='archive.zip', help='path to archive zip (default archive.zip)')
    ap.add_argument('--out_dir', default='data/processed', help='output processed dataset dir')
    ap.add_argument('--val_ratio', type=float, default=0.10)
    ap.add_argument('--test_ratio', type=float, default=0.10)
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args()

    zip_path = Path(args.zip)
    if not zip_path.exists():
        print(f"Zip {zip_path} not found in cwd. Looking for /mnt/data/archive.zip ...")
        maybe = Path('/mnt/data/archive.zip')
        if maybe.exists():
            zip_path = maybe
            print("Found", zip_path)
        else:
            print("No zip found. Exiting.")
            sys.exit(1)

    extract_dir = Path('data/raw')
    if extract_dir.exists() and not args.force:
        print(f"{extract_dir} already exists (use --force to re-extract).")
    else:
        print("Extracting zip to", extract_dir)
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, 'r') as z:
            z.extractall(extract_dir)

    dataset_root = find_dataset_root(str(extract_dir))
    if dataset_root is None:
        print("Couldn't locate the dataset root automatically. Please inspect data/raw and rerun.")
        sys.exit(1)
    print("Dataset root:", dataset_root)

    class_dirs = map_class_dirs(dataset_root)
    print("Detected class dirs:", class_dirs)
    if set(class_dirs.keys()) != {'benign','malignant','normal'}:
        print("Warning: didn't detect all three classes. Found:", class_dirs.keys())

    items = collect_image_paths(class_dirs)
    print("Total labeled images found:", len(items))
    if len(items) < 50:
        print("Warning: dataset looks very small. Check that extraction worked correctly.")

    # create out dir
    out_dir = Path(args.out_dir)
    if out_dir.exists():
        print(f"{out_dir} exists. Use --force to overwrite contents.")
    out_dir.mkdir(parents=True, exist_ok=True)

    copy_split(items, str(out_dir), args.val_ratio, args.test_ratio)

if __name__ == '__main__':
    main()
