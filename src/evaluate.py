"""
evaluate.py

Script utilizado para evaluar distintos modelos de clasificación de emociones
entrenados con el dataset DAiSEE. Este archivo compara modelos como ResNet18,
VGG16 y MobileNetV2 usando un conjunto de test previamente preprocesado.

Principales funciones:
- Cargar los pesos de cada modelo.
- Ejecutar inferencias sobre el dataset de test.
- Calcular métricas de rendimiento (accuracy, F1-score, recall).
- Generar matrices de confusión por modelo.
- Exportar resumen comparativo en formato CSV.
"""

import torch
import torch.nn as nn
from torchvision import models, datasets, transforms
from torch.utils.data import DataLoader
from sklearn.metrics import (
    confusion_matrix, ConfusionMatrixDisplay, classification_report, accuracy_score
)
import matplotlib.pyplot as plt
import os
import pandas as pd


# CONFIGURACIÓN GENERAL

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DATA_DIR = "data/frames/test_balanced"
os.makedirs("outputs", exist_ok=True)


# TRANSFORMACIONES Y DATASET

test_tfms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# Carga del dataset de test desde las carpetas estructuradas por clase.
test_ds = datasets.ImageFolder(DATA_DIR, transform=test_tfms)
test_dl = DataLoader(test_ds, batch_size=32, shuffle=False)
class_names = test_ds.classes
print(f" Clases detectadas: {class_names}")


# FUNCIÓN GENERAL DE EVALUACIÓN

def evaluate_model(model_name, model, ckpt_path):
    """
    Evalúa un modelo específico usando el conjunto de test.

    Pasos:
    1. Carga de pesos desde el checkpoint.
    2. Ejecución del modelo en modo evaluación.
    3. Recolección de predicciones y etiquetas reales.
    4. Cálculo de métricas (accuracy, F1-score).
    5. Generación y guardado de la matriz de confusión.
    """
    print(f"\n Evaluando {model_name}")

    if not os.path.exists(ckpt_path):
        print(f"No se encontró {ckpt_path}")
        return None

    # Cargar pesos (seguro contra Pickle)
    state = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    if "model_state_dict" in state:
        state = state["model_state_dict"]

    model.load_state_dict(state, strict=False)
    model.to(DEVICE)
    model.eval()

    y_true, y_pred = [], []

    with torch.no_grad():
        for x, y in test_dl:
            x, y = x.to(DEVICE), y.to(DEVICE)
            preds = model(x)
            y_true.extend(y.cpu().numpy())
            y_pred.extend(preds.argmax(1).cpu().numpy())

    # === MÉTRICAS ===
    acc = accuracy_score(y_true, y_pred)
    report = classification_report(
        y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0
    )
    print(f"Accuracy de {model_name}: {acc:.4f}")

    # === MATRIZ DE CONFUSIÓN ===
    cm = confusion_matrix(y_true, y_pred, normalize="true")
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)

    plt.figure(figsize=(7, 6))
    disp.plot(cmap="Blues", values_format=".2f", ax=plt.gca(), colorbar=True)
    plt.title(f"Matriz de Confusión - {model_name}")
    plt.tight_layout()

    path_out = f"outputs/confusion_{model_name}.png"
    plt.savefig(path_out)
    print(f"Guardada matriz en: {path_out}")
    plt.show(block=False)
    plt.pause(2)
    plt.close()

    return {
        "model": model_name,
        "accuracy": acc,
        **{f"{cls}_F1": report[cls]["f1-score"] for cls in class_names},
        "macro_F1": report["macro avg"]["f1-score"],
        "macro_Recall": report["macro avg"]["recall"],
    }

# MODELOS A EVALUAR
MODELS = [
    ("Modelo_Optimizado", models.resnet18(weights=None), "checkpoints/best_model.pth"),
    ("VGG16", models.vgg16(weights=None), "checkpoints/VGG16_best.pth"),
    ("MobileNetV2", models.mobilenet_v2(weights=None), "checkpoints/MobileNetV2_best.pth")
]

# Ajustar salidas
for name, model, _ in MODELS:
    if "resnet" in name.lower() or "optimizado" in name.lower():
        model.fc = nn.Linear(model.fc.in_features, len(class_names))
    elif "vgg" in name.lower():
        model.classifier[6] = nn.Linear(4096, len(class_names))
    elif "mobilenet" in name.lower():
        model.classifier[1] = nn.Linear(1280, len(class_names))

results = []
for name, model, path in MODELS:
    result = evaluate_model(name, model, path)
    if result:
        results.append(result)

# RESUMEN FINAL
if results:
    df = pd.DataFrame(results)
    print("\n RESUMEN COMPARATIVO FINAL:")
    print(df.round(4))
    df.to_csv("outputs/resumen_comparativo_modelos.csv", index=False)
    print("Guardado resumen en: outputs/resumen_comparativo_modelos.csv")
else:
    print("No se generaron resultados (verifica rutas o pesos).")
