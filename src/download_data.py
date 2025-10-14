import os, zipfile, subprocess, shutil
from pathlib import Path

DATASET_SLUG = "vencerlanz09/agricultural-pests-image-dataset"
RAW_DIR = Path("data/raw")
ZIP_PATH = RAW_DIR / "agricultural-pests-image-dataset.zip"
DST_DIR = Path("data/pests")

IMAGE_EXTS = {".jpg",".jpeg",".png",".bmp",".gif",".webp"}

def ensure_kaggle_creds():
    kp = Path.home() / ".kaggle" / "kaggle.json"
    if not kp.exists():
        raise FileNotFoundError(
            "No se encontró ~/.kaggle/kaggle.json.\n"
            "Descárgalo en Kaggle (Settings → API → Create New API Token)."
        )
    os.chmod(kp, 0o600)

def download_and_unzip():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    ensure_kaggle_creds()
    if not ZIP_PATH.exists():
        print("📦 Descargando dataset de Kaggle...")
        subprocess.check_call(["kaggle","datasets","download","-d",DATASET_SLUG,"-p",str(RAW_DIR)])
    else:
        print("✅ Zip ya existe, omito descarga.")
    print("📂 Descomprimiendo...")
    with zipfile.ZipFile(ZIP_PATH, "r") as z:
        z.extractall(RAW_DIR)

def has_images(dirpath: Path, min_imgs: int = 1) -> bool:
    if not dirpath.is_dir():
        return False
    cnt = sum(1 for p in dirpath.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    return cnt >= min_imgs

def find_classes_root(min_classes: int = 8):
    """
    Busca el directorio que tenga mayor cantidad de subcarpetas
    con imágenes (>= min_classes).
    """
    best_root, best_count = None, 0
    for root, dirs, _ in os.walk(RAW_DIR):
        root_path = Path(root)
        # hijos directos que son carpetas con imágenes
        class_dirs = [d for d in dirs if has_images(root_path / d, min_imgs=1)]
        if len(class_dirs) > best_count:
            best_count = len(class_dirs)
            best_root = root_path
    if not best_root or best_count < min_classes:
        raise RuntimeError("No se encontró carpeta con clases luego de descomprimir.")
    print(f"🔎 Carpeta de clases detectada: {best_root} ({best_count} clases)")
    return best_root

def copy_classes(root: Path):
    if DST_DIR.exists():
        shutil.rmtree(DST_DIR)
    DST_DIR.mkdir(parents=True, exist_ok=True)

    copied = 0
    for d in sorted((root).iterdir()):
        if d.is_dir() and has_images(d, 1):
            shutil.copytree(d, DST_DIR / d.name)
            copied += 1
    if copied == 0:
        raise RuntimeError("No se copiaron clases; verifique estructura del dataset.")
    print(f"✅ Dataset listo en {DST_DIR} ({copied} clases)")

def main():
    download_and_unzip()
    root = find_classes_root()
    copy_classes(root)

if __name__ == "__main__":
    main()
