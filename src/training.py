# src/training.py
import os
import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, WeightedRandomSampler
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR
from tqdm import tqdm
import numpy as np

# ======================
# Configuración
# ======================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_DIR = "data/frames"
CKPT_DIR = "checkpoints"
os.makedirs(CKPT_DIR, exist_ok=True)
CKPT_PATH = os.path.join(CKPT_DIR, "best_model.pth")
EPOCHS = 40
BATCH_SIZE = 32
LR = 1e-4

# ======================
# Transformaciones
# ======================
train_tfms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3),
    transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])

val_tfms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])

# ======================
# Dataset
# ======================
train_ds = datasets.ImageFolder(os.path.join(DATA_DIR, "train"), transform=train_tfms)
val_ds   = datasets.ImageFolder(os.path.join(DATA_DIR, "validation"), transform=val_tfms)

class_names = train_ds.classes
print(f"📂 Classes: {class_names}")

# ======================
# Oversampling balanceado
# ======================
targets = [label for _, label in train_ds.samples]
class_counts = np.bincount(targets)

print(f"📊 Class sample counts (train): {dict(zip(class_names, class_counts))}")

# Encontrar clase minoritaria
min_count = min(class_counts)
# Ajustamos los pesos: clases minoritarias se repiten más
weights = []
for label in targets:
    if label in [class_names.index("Confundido"), class_names.index("Frustrado")]:
        # Forzar oversampling extra para que no se pierdan
        weights.append(1.0 / (class_counts[label] * 0.5))
    else:
        # A las mayoritarias les bajamos un poco la probabilidad
        weights.append(1.0 / (class_counts[label] * 2.0))

sampler = WeightedRandomSampler(weights, num_samples=len(train_ds), replacement=True)

# ======================
# DataLoaders
# ======================
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler, num_workers=0)
val_loader   = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

print(f"🔢 Train samples: {len(train_ds)} Validation samples: {len(val_ds)}")

# ======================
# Modelo
# ======================
model = models.resnet18(weights="IMAGENET1K_V1")
num_feats = model.fc.in_features
model.fc = nn.Linear(num_feats, len(class_names))
model = model.to(DEVICE)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LR)
scheduler = StepLR(optimizer, step_size=10, gamma=0.5)

# ======================
# Entrenamiento
# ======================
best_acc = 0.0

for epoch in range(EPOCHS):
    print(f"\n🔄 Epoch {epoch+1}/{EPOCHS}")

    # ---- Training ----
    model.train()
    running_loss, running_corrects = 0.0, 0
    pbar = tqdm(train_loader, desc="Entrenando")
    for inputs, labels in pbar:
        inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(inputs)
        _, preds = torch.max(outputs, 1)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        running_corrects += torch.sum(preds == labels.data).item()
        pbar.set_postfix(loss=loss.item())

    epoch_loss = running_loss / len(train_ds)
    epoch_acc = running_corrects / len(train_ds)
    print(f"🟢 Train Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}")

    # ---- Validation ----
    model.eval()
    val_loss, val_corrects = 0.0, 0
    with torch.no_grad():
        for inputs, labels in tqdm(val_loader, desc="Validando"):
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            loss = criterion(outputs, labels)

            val_loss += loss.item() * inputs.size(0)
            val_corrects += torch.sum(preds == labels.data).item()

    val_loss = val_loss / len(val_ds)
    val_acc = val_corrects / len(val_ds)
    print(f"🔵 Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}")

    scheduler.step()

    # ---- Guardar mejor modelo ----
    if val_acc > best_acc:
        best_acc = val_acc
        torch.save(model.state_dict(), CKPT_PATH)
        print(f"💾 Modelo guardado con Acc {best_acc:.4f}")

print(f"\n✅ Entrenamiento finalizado. Mejor Acc en validación: {best_acc:.4f}")
