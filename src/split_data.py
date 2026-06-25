# src/split_data.py
import os, shutil, random
from glob import glob

SRC = "data/pests"
OUT = "data/split"
RATIOS = (0.7, 0.15, 0.15)  # train / val / test
SEED = 42
IMAGE_EXTS = [".jpg", ".jpeg", ".png", ".bmp"]

def reset_dir(p):
    if os.path.exists(p):
        shutil.rmtree(p)
    os.makedirs(p)

def validate_inputs():
    if abs(sum(RATIOS)-1.0) >= 1e-6:
        raise ValueError(f"RATIOS debe sumar 1.0, pero suma {sum(RATIOS):.6f}")
    if not os.path.isdir(SRC):
        raise FileNotFoundError(
            f"No existe la carpeta {SRC}. Ejecuta primero: python src/download_data.py"
        )
    classes = sorted([d for d in os.listdir(SRC) if os.path.isdir(os.path.join(SRC, d))])
    if not classes:
        raise ValueError(f"No se encontraron clases dentro de {SRC}")
    return classes

def get_images(cls):
    class_dir = os.path.join(SRC, cls)
    return sorted(sum([glob(os.path.join(class_dir, f"*{ext}")) for ext in IMAGE_EXTS], []))

def main():
    classes = validate_inputs()
    random.seed(SEED)
    for part in ["train","val","test"]:
        reset_dir(os.path.join(OUT, part))

    summary = []
    for cls in classes:
        imgs = get_images(cls)
        if not imgs:
            print(f"⚠️  Clase sin imágenes válidas, se omite: {cls}")
            continue
        random.shuffle(imgs)
        n = len(imgs)
        n_train = max(1, int(RATIOS[0]*n))
        n_val = max(1, int(RATIOS[1]*n))
        splits = {
            "train": imgs[:n_train],
            "val": imgs[n_train:n_train+n_val],
            "test": imgs[n_train+n_val:]
        }
        for split, lst in splits.items():
            dst_dir = os.path.join(OUT, split, cls)
            os.makedirs(dst_dir, exist_ok=True)
            for src in lst:
                shutil.copy2(src, os.path.join(dst_dir, os.path.basename(src)))
        summary.append((cls, len(splits["train"]), len(splits["val"]), len(splits["test"]), n))

    if not summary:
        raise ValueError(f"No se encontraron imágenes válidas en las clases de {SRC}")

    print("✅ Split creado en data/split/{train,val,test}")
    print("\nResumen por clase:")
    print("clase | train | val | test | total")
    for cls, n_train, n_val, n_test, total in summary:
        print(f"{cls} | {n_train} | {n_val} | {n_test} | {total}")
        if n_test == 0:
            print(f"⚠️  Advertencia: la clase {cls} quedó con test vacío")

if __name__ == "__main__":
    main()
