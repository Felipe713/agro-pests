# src/split_data.py
import os, shutil, random
from glob import glob

SRC = "data/pests"
OUT = "data/split"
RATIOS = (0.7, 0.15, 0.15)  # train / val / test
SEED = 42

def reset_dir(p):
    if os.path.exists(p):
        shutil.rmtree(p)
    os.makedirs(p)

def main():
    assert abs(sum(RATIOS)-1.0) < 1e-6
    random.seed(SEED)
    for part in ["train","val","test"]:
        reset_dir(os.path.join(OUT, part))

    classes = sorted([d for d in os.listdir(SRC) if os.path.isdir(os.path.join(SRC, d))])
    for cls in classes:
        imgs = sorted(sum([glob(os.path.join(SRC, cls, f"*{ext}")) for ext in [".jpg",".jpeg",".png",".bmp"]], []))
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
    print("✅ Split creado en data/split/{train,val,test}")

if __name__ == "__main__":
    main()
