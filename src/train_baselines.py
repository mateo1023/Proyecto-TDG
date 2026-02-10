# src/train_baselines.py
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms, models
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

# =========================
# Configuración
# =========================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_DIR = "data/frames"
BATCH_SIZE = 32
EPOCHS = 10
LR = 1e-4
VAL_SPLIT = 0.2  # 20% validación

# Transformaciones
train_tfms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

val_tfms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# =========================
# Dataset y Split Train/Val
# =========================
full_dataset = datasets.ImageFolder(os.path.join(DATA_DIR, "train"), transform=train_tfms)
num_val = int(len(full_dataset) * VAL_SPLIT)
num_train = len(full_dataset) - num_val

train_ds, val_ds = random_split(full_dataset, [num_train, num_val])

# aplicamos las transformaciones de validación al subset val
val_ds.dataset.transform = val_tfms

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

classes = full_dataset.classes
print(f"📂 Classes: {classes}")
print(f"🧮 Train samples: {len(train_ds)} | Val samples: {len(val_ds)}")

# =========================
# Función de entrenamiento
# =========================
def train_model(model, name):
    print(f"\n🔄 Entrenando modelo: {name}")
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)

    best_acc = 0.0

    for epoch in range(EPOCHS):
        print(f"\nEpoch {epoch+1}/{EPOCHS}")

        # ---- Entrenamiento ----
        model.train()
        running_loss, running_corrects = 0.0, 0
        for inputs, labels in tqdm(train_loader, desc="Entrenando"):
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(preds == labels.data)

        epoch_loss = running_loss / len(train_ds)
        epoch_acc = running_corrects.double() / len(train_ds)
        print(f"🟢 Train Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}")

        # ---- Validación ----
        model.eval()
        val_corrects, all_preds, all_labels = 0, [], []
        with torch.no_grad():
            for inputs, labels in tqdm(val_loader, desc="Validando"):
                inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                val_corrects += torch.sum(preds == labels.data)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        val_acc = val_corrects.double() / len(val_ds)
        print(f"🔵 Val Acc: {val_acc:.4f}")

        if val_acc > best_acc:
            best_acc = val_acc
            os.makedirs("checkpoints", exist_ok=True)
            torch.save(model.state_dict(), f"checkpoints/{name}_best.pth")
            print(f"💾 Guardado mejor modelo de {name}")

    # =========================
    # Reporte y matriz
    # =========================
    cm = confusion_matrix(all_labels, all_preds, labels=list(range(len(classes))))
    cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]  # Normalizada

    plt.figure(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt=".2f", xticklabels=classes, yticklabels=classes, cmap="Blues")
    plt.title(f"Matriz de Confusión Normalizada - {name}")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.show()

    print("\n📊 Reporte de clasificación:")
    print(classification_report(all_labels, all_preds, target_names=classes))

# =========================
# MODELOS
# =========================
# VGG16
vgg16 = models.vgg16(weights="IMAGENET1K_V1")
vgg16.classifier[6] = nn.Linear(vgg16.classifier[6].in_features, len(classes))
vgg16 = vgg16.to(DEVICE)

# MobileNetV2
mobilenet = models.mobilenet_v2(weights="IMAGENET1K_V1")
mobilenet.classifier[1] = nn.Linear(mobilenet.classifier[1].in_features, len(classes))
mobilenet = mobilenet.to(DEVICE)

# =========================
# ENTRENAR Y EVALUAR
# =========================
train_model(vgg16, "VGG16")
train_model(mobilenet, "MobileNetV2")
