# src/train.py
import os, time, torch
from torch import nn, optim
from torchvision import models, transforms, datasets
from torch.utils.data import DataLoader
from tqdm import tqdm

DATA_DIR = "data/split"
MODEL_DIR = "models"
BATCH = int(os.environ.get("BATCH", "32"))
EPOCHS = int(os.environ.get("EPOCHS", "3"))
LR = float(os.environ.get("LR", "1e-3"))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
WORKERS = int(os.environ.get("WORKERS", "0"))  # 0 = sin multiprocessing (evita /dev/shm)
PIN_MEMORY = bool(int(os.environ.get("PIN_MEMORY", "0")))  # 0/1


def get_loaders():
    mean = [0.485, 0.456, 0.406]
    std  = [0.229, 0.224, 0.225]
    train_t = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomResizedCrop(224, scale=(0.8,1.0)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])
    eval_t = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])
    train_ds = datasets.ImageFolder(os.path.join(DATA_DIR, "train"), transform=train_t)
    val_ds   = datasets.ImageFolder(os.path.join(DATA_DIR, "val"),   transform=eval_t)
    train_ld = DataLoader(
    train_ds, batch_size=BATCH, shuffle=True,
    num_workers=WORKERS, pin_memory=PIN_MEMORY,
    persistent_workers=WORKERS > 0
    )
    val_ld = DataLoader(
    val_ds, batch_size=BATCH, shuffle=False,
    num_workers=WORKERS, pin_memory=PIN_MEMORY,
    persistent_workers=WORKERS > 0
    )
    return train_ld, val_ld, train_ds.classes

def epoch(model, loader, criterion, optimizer=None):
    train_mode = optimizer is not None
    model.train() if train_mode else model.eval()
    running, correct, total = 0.0, 0, 0
    for x,y in tqdm(loader, desc="train" if train_mode else "val"):
        x,y = x.to(DEVICE), y.to(DEVICE)
        if train_mode: optimizer.zero_grad()
        out = model(x)
        loss = criterion(out, y)
        if train_mode:
            loss.backward()
            optimizer.step()
        running += loss.item() * x.size(0)
        preds = out.argmax(1)
        correct += (preds==y).sum().item()
        total += y.size(0)
    return running/total, correct/total

def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    train_ld, val_ld, classes = get_loaders()

    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=LR)

    best_acc, best_path = 0.0, os.path.join(MODEL_DIR, "resnet18.pth")
    for epoch_idx in range(1, EPOCHS+1):
        t0 = time.time()
        tr_loss, tr_acc = epoch(model, train_ld, criterion, optimizer)
        val_loss, val_acc = epoch(model, val_ld, criterion, None)
        dt = time.time()-t0
        print(f"[{epoch_idx}/{EPOCHS}] tr {tr_loss:.4f}/{tr_acc:.3f} | val {val_loss:.4f}/{val_acc:.3f} | {dt:.1f}s")
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({"state_dict": model.state_dict(), "classes": classes}, best_path)
            print(f"💾 Guardado: {best_path} (val acc={best_acc:.3f})")

if __name__ == "__main__":
    main()
