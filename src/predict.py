import sys, torch
from PIL import Image
from torchvision import transforms, models
from torch import nn
import torch.nn.functional as F

MODEL_PATH = "models/resnet18.pth"

def load_model():
    ckpt = torch.load(MODEL_PATH, map_location="cpu")
    classes = ckpt["classes"]
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()
    return model, classes

def preprocess(img_path):
    t = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])
    img = Image.open(img_path).convert("RGB")
    return t(img).unsqueeze(0)

def main(img_path):
    print(f"📄 Imagen: {img_path}")
    print(f"📦 Cargando modelo desde: {MODEL_PATH}")
    model, classes = load_model()
    x = preprocess(img_path)
    with torch.no_grad():
        logits = model(x)
        probs = F.softmax(logits, dim=1)[0]
        topk = torch.topk(probs, k=min(5, len(classes)))
        pred_idx = topk.indices[0].item()
        print(f"✅ Predicción: {classes[pred_idx]}")
        print("🔝 Top-5:")
        for p, i in zip(topk.values.tolist(), topk.indices.tolist()):
            print(f"  - {classes[i]}: {p:.3f}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Uso: python src/predict.py <ruta_imagen>")
        sys.exit(1)
    try:
        main(sys.argv[1])
    except Exception as e:
        print("❌ Error en inferencia:", repr(e))
        sys.exit(2)
