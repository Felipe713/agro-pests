import os

import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, models
from tqdm import tqdm

from config import DATA_DIR, MODEL_PATH
from image_transforms import get_eval_transforms

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH = int(os.environ.get("BATCH", "32"))
WORKERS = int(os.environ.get("WORKERS", "0"))
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def validate_inputs(test_dir):
    if not os.path.isfile(MODEL_PATH):
        raise FileNotFoundError(
            f"No existe el checkpoint {MODEL_PATH}. Entrena primero con: python src/train.py"
        )
    if not os.path.isdir(test_dir):
        raise FileNotFoundError(
            f"No existe la carpeta {test_dir}. Crea el split con: python src/split_data.py"
        )
    image_count = 0
    for root, _, files in os.walk(test_dir):
        image_count += sum(
            1 for filename in files if os.path.splitext(filename)[1].lower() in IMAGE_EXTS
        )
    if image_count == 0:
        raise ValueError(f"La carpeta {test_dir} no tiene imágenes válidas para evaluar")


def load_model():
    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
    classes = checkpoint["classes"]

    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.to(DEVICE)
    model.eval()

    return model, classes


def get_test_loader(classes):
    test_dir = os.path.join(DATA_DIR, "test")
    validate_inputs(test_dir)

    test_ds = datasets.ImageFolder(test_dir, transform=get_eval_transforms())
    if test_ds.classes != classes:
        raise ValueError(
            "Las clases del checkpoint no coinciden con data/split/test. "
            f"Checkpoint: {classes}. Test: {test_ds.classes}"
        )

    test_ld = DataLoader(
        test_ds,
        batch_size=BATCH,
        shuffle=False,
        num_workers=WORKERS,
        persistent_workers=WORKERS > 0,
    )
    return test_ld


def evaluate(model, loader):
    criterion = nn.CrossEntropyLoss()
    running_loss, correct, total = 0.0, 0, 0
    all_targets, all_preds = [], []

    with torch.no_grad():
        for x, y in tqdm(loader, desc="test"):
            x, y = x.to(DEVICE), y.to(DEVICE)
            logits = model(x)
            loss = criterion(logits, y)

            preds = logits.argmax(1)
            running_loss += loss.item() * x.size(0)
            correct += (preds == y).sum().item()
            total += y.size(0)
            all_targets.extend(y.cpu().tolist())
            all_preds.extend(preds.cpu().tolist())

    return running_loss / total, correct / total, all_targets, all_preds


def main():
    test_dir = os.path.join(DATA_DIR, "test")
    validate_inputs(test_dir)

    print(f"📦 Checkpoint: {MODEL_PATH}")
    print(f"🧠 Device: {DEVICE}")
    print(f"🧪 Split: {test_dir}")

    model, classes = load_model()
    test_ld = get_test_loader(classes)
    loss, acc, targets, preds = evaluate(model, test_ld)

    print("\nResultados en test")
    print(f"Loss promedio: {loss:.4f}")
    print(f"Accuracy: {acc:.4f}")

    print("\nClassification report")
    print(classification_report(targets, preds, target_names=classes, digits=4))

    print("Matriz de confusión")
    print(confusion_matrix(targets, preds, labels=list(range(len(classes)))))


if __name__ == "__main__":
    main()
