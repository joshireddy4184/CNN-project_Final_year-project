"""
Download FER2013 and CK+ datasets automatically.
Tries: 1) Kaggle API  2) Hugging Face datasets (no API key needed).
"""
import os
import subprocess
import sys
from pathlib import Path

import config

def run_cmd(cmd, cwd=None):
    """Run shell command; return True on success."""
    print(f"Running: {' '.join(cmd)}")
    r = subprocess.run(cmd, cwd=cwd or config.BASE_DIR, shell=(os.name == "nt"))
    return r.returncode == 0

def _fer2013_csv_path():
    return os.path.join(config.DATA_DIR, "fer2013.csv")

def download_fer2013_kaggle():
    """Download FER2013 from Kaggle (msambare/fer2013). Returns True if success."""
    zip_path = os.path.join(config.DATA_DIR, "fer2013.zip")
    if not run_cmd([
        sys.executable, "-m", "kaggle", "datasets", "download",
        "-d", "msambare/fer2013",
        "-p", config.DATA_DIR,
    ]):
        return False
    import zipfile
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(config.DATA_DIR)
    if os.path.exists(zip_path):
        os.remove(zip_path)
    for root, _, files in os.walk(config.DATA_DIR):
        if "fer2013.csv" in files:
            src = os.path.join(root, "fer2013.csv")
            if os.path.dirname(src) != config.DATA_DIR:
                import shutil
                shutil.copy(src, _fer2013_csv_path())
            break
    return os.path.exists(_fer2013_csv_path())

def download_fer2013_huggingface():
    """Download FER2013 via Hugging Face datasets and save as CSV. No API key needed."""
    try:
        from datasets import load_dataset
    except ImportError:
        print("Install: pip install datasets")
        return False
    print("Downloading FER2013 from Hugging Face (Jeneral/fer-2013)...")
    ds = load_dataset("Jeneral/fer-2013", trust_remote_code=True)
    rows = []
    for split in ["train", "test"]:
        if split not in ds:
            continue
        usage = "Training" if split == "train" else "PublicTest"
        for ex in ds[split]:
            # Detect keys (HF dataset from pickle may have emotion/pixels/usage)
            label = ex.get("emotion") if "emotion" in ex else ex.get("label", ex.get("labels", 0))
            pixels = ex.get("pixels") or ex.get("pixel_values")
            if pixels is None and "img_bytes" in ex:
                import io
                from PIL import Image
                img = Image.open(io.BytesIO(ex["img_bytes"])).convert("L")
                pixels = list(img.getdata())
            if pixels is None:
                for k in ex:
                    if "pixel" in k.lower() or "image" in k.lower():
                        pixels = ex[k]
                        break
            if pixels is None:
                continue
            if hasattr(pixels, "numpy"):
                pixels = " ".join(str(int(x)) for x in pixels.flatten().tolist())
            elif hasattr(pixels, "__iter__") and not isinstance(pixels, str):
                pixels = " ".join(str(int(p)) for p in pixels)
            if isinstance(label, (list, tuple)):
                label = int(label[0]) if label else 0
            rows.append((int(label), pixels, usage))
    if not rows:
        return False
    out = _fer2013_csv_path()
    with open(out, "w") as f:
        f.write("emotion,pixels,Usage\n")
        for emotion, pixels, usage in rows:
            f.write(f"{emotion},\"{pixels}\",{usage}\n")
    print(f"Saved {len(rows)} rows to {out}")
    return True

def download_fer2013():
    """Download FER2013: try Kaggle, then Hugging Face."""
    for p in [_fer2013_csv_path(), os.path.join(config.FER2013_DIR, "fer2013.csv")]:
        if os.path.exists(p):
            print("FER2013 already present. Skipping download.")
            return
    if download_fer2013_kaggle():
        print("FER2013 download (Kaggle) done.")
        return
    print("Kaggle failed or not configured. Trying Hugging Face...")
    if download_fer2013_huggingface():
        print("FER2013 download (Hugging Face) done.")
        return
    raise RuntimeError(
        "Could not download FER2013. Options: 1) Set up Kaggle API (kaggle.json in ~/.kaggle/), "
        "2) pip install datasets and run again, or 3) Download from Kaggle and put fer2013.csv in data/"
    )

def download_ckplus():
    """Download CK+ from Kaggle (shuvoalok/ck-dataset or similar)."""
    # Try common Kaggle CK+ dataset names
    ck_zip = os.path.join(config.DATA_DIR, "ck+.zip")
    if os.path.isdir(config.CK_DIR) and any(Path(config.CK_DIR).rglob("*.png")):
        print("CK+ images already present. Skipping download.")
        return
    try:
        run_cmd([
            sys.executable, "-m", "kaggle", "datasets", "download",
            "-d", "shuvoalok/ck-dataset",
            "-p", config.DATA_DIR,
        ])
    except Exception as e:
        print(f"CK+ download failed (optional): {e}")
        print("You can download CK+ manually from Kaggle and place in data/ck+")
        return
    import zipfile
    for zname in Path(config.DATA_DIR).glob("*.zip"):
        if "ck" in zname.name.lower() or "cohn" in zname.name.lower():
            with zipfile.ZipFile(zname, "r") as z:
                z.extractall(config.DATA_DIR)
            zname.unlink()
            break
    print("CK+ download/extract attempted.")

if __name__ == "__main__":
    os.makedirs(config.DATA_DIR, exist_ok=True)
    download_fer2013()
    download_ckplus()
    print("Dataset download complete.")
