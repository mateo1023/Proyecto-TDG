"""
performance_test.py

"""

import torch
import torch.nn as nn
from torchvision import models, transforms
from torch.utils.data import DataLoader, Dataset
import time
import json
import os
from PIL import Image
import numpy as np
import pandas as pd

# ====================
# CONFIGURACIÓN 
# ====================
CHECKPOINTS = {
    "ResNet-18 Optimizado": "checkpoints/best_model.pth",
    "VGG16": "checkpoints/VGG16_best.pth", 
    "MobileNetV2": "checkpoints/MobileNetV2_best.pth"
}

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NUM_IMAGENES_PRUEBA = 100
BATCH_SIZE = 1  # Simula uso real (una imagen a la vez)

# ============================================================================
# DATASET SINTÉTICO
# ============================================================================
class ImagenesSinteticas(Dataset):
    """Genera imágenes RGB aleatorias de 224x224 para pruebas"""
    def __init__(self, num_imagenes=100):
        self.num_imagenes = num_imagenes
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
    
    def __len__(self):
        return self.num_imagenes
    
    def __getitem__(self, idx):
        # Imagen aleatoria RGB 224x224
        img_array = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        img = Image.fromarray(img_array)
        return self.transform(img), 0  # Label dummy

# ============================================================================
# FUNCIÓN PARA CARGAR MODELOS
# ============================================================================
def cargar_modelo(nombre_modelo, ruta_checkpoint, num_clases=4):
    """Carga el modelo con su arquitectura específica"""
    
    # Crear arquitectura base
    if "resnet" in nombre_modelo.lower() or "optimizado" in nombre_modelo.lower():
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_clases)
        
    elif "vgg" in nombre_modelo.lower():
        model = models.vgg16(weights=None)
        model.classifier[6] = nn.Linear(4096, num_clases)
        
    elif "mobilenet" in nombre_modelo.lower():
        model = models.mobilenet_v2(weights=None)
        model.classifier[1] = nn.Linear(1280, num_clases)
    else:
        raise ValueError(f"Arquitectura no reconocida: {nombre_modelo}")
    
    # Cargar pesos
    print(f"  Cargando checkpoint: {ruta_checkpoint}")
    checkpoint = torch.load(ruta_checkpoint, map_location=DEVICE, weights_only=False)
    
    # Extraer state_dict si está empaquetado
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint
    
    model.load_state_dict(state_dict, strict=False)
    model.to(DEVICE)
    model.eval()
    
    print(f"  Modelo cargado exitosamente")
    return model

# ============================================================================
# FUNCIÓN PARA MEDIR TIEMPO DE INFERENCIA
# ============================================================================
def medir_tiempo_inferencia(model, dataloader):
    """Mide tiempo promedio de inferencia en milisegundos"""
    
    tiempos = []
    
    print(f"   Midiendo {len(dataloader)} inferencias...")
    
    with torch.no_grad():
        for i, (imagen, _) in enumerate(dataloader):
            imagen = imagen.to(DEVICE)
            
            # Sincronizar GPU antes de medir
            if DEVICE == "cuda":
                torch.cuda.synchronize()
            
            inicio = time.time()
            _ = model(imagen)
            
            # Sincronizar GPU después de medir
            if DEVICE == "cuda":
                torch.cuda.synchronize()
            
            fin = time.time()
            tiempo_ms = (fin - inicio) * 1000  # Convertir a milisegundos
            tiempos.append(tiempo_ms)
            
            # Mostrar progreso cada 20 imágenes
            if (i + 1) % 20 == 0:
                print(f"     Procesadas {i+1}/{len(dataloader)} imágenes...")
    
    return {
        "promedio_ms": round(np.mean(tiempos), 1),
        "desviacion_estandar_ms": round(np.std(tiempos), 1),
        "minimo_ms": round(np.min(tiempos), 1),
        "maximo_ms": round(np.max(tiempos), 1)
    }

# ============================================================================
# FUNCIÓN PARA MEDIR MEMORIA GPU
# ============================================================================
def medir_memoria_gpu(model):
    """Mide uso máximo de memoria GPU durante inferencia"""
    
    if DEVICE != "cuda":
        return {
            "memoria_mb": 0,
            "nota": "CPU mode - sin GPU disponible"
        }
    
    # Resetear estadísticas de memoria
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.empty_cache()
    
    # Hacer una inferencia de prueba
    imagen_prueba = torch.randn(1, 3, 224, 224).to(DEVICE)
    with torch.no_grad():
        _ = model(imagen_prueba)
    
    # Obtener memoria máxima usada
    memoria_bytes = torch.cuda.max_memory_allocated()
    memoria_mb = memoria_bytes / (1024 ** 2)
    
    return {
        "memoria_mb": round(memoria_mb, 1),
        "memoria_gb": round(memoria_mb / 1024, 3)
    }

# ============================================================================
# FUNCIÓN PARA CONTAR PARÁMETROS
# ============================================================================
def contar_parametros(model):
    """Cuenta parámetros totales y entrenables del modelo"""
    
    total = sum(p.numel() for p in model.parameters())
    entrenables = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    return {
        "total": total,
        "entrenables": entrenables,
        "millones": round(total / 1e6, 1)
    }

# ============================================================================
# FUNCIÓN PRINCIPAL
# ============================================================================
def ejecutar_plan_pruebas():
    """Ejecuta el plan de pruebas completo y genera la Tabla 5"""
    
    print("\n" + "="*70)
    print("  PLAN DE PRUEBAS - TRABAJO DE GRADO")
    print("  Sistema de Reconocimiento de Emociones")
    print("="*70)
    print(f"\n Dispositivo: {DEVICE}")
    print(f"Número de imágenes de prueba: {NUM_IMAGENES_PRUEBA}")
    print(f"Batch size: {BATCH_SIZE}\n")
    
    # Crear dataset
    dataset = ImagenesSinteticas(num_imagenes=NUM_IMAGENES_PRUEBA)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    resultados = []
    
    # Probar cada modelo
    for nombre_modelo, ruta_checkpoint in CHECKPOINTS.items():
        
        print("\n" + "-"*70)
        print(f"Evaluando: {nombre_modelo}")
        print("-"*70)
        
        # Verificar que existe el checkpoint
        if not os.path.exists(ruta_checkpoint):
            print(f"  ERROR: No se encontró {ruta_checkpoint}")
            print(f"     Por favor verifica la ruta en la línea 17 del script")
            continue
        
        try:
            # 1. Cargar modelo
            modelo = cargar_modelo(nombre_modelo, ruta_checkpoint)
            
            # 2. Medir tiempo de inferencia
            print(f"\n   Midiendo velocidad de inferencia...")
            metricas_tiempo = medir_tiempo_inferencia(modelo, dataloader)
            
            # 3. Medir memoria GPU
            print(f"   Midiendo uso de memoria GPU...")
            metricas_memoria = medir_memoria_gpu(modelo)
            
            # 4. Contar parámetros
            print(f"   Contando parámetros del modelo...")
            metricas_parametros = contar_parametros(modelo)
            
            # 5. Consolidar resultados
            resultado = {
                "Modelo": nombre_modelo,
                "Tiempo Promedio (ms)": metricas_tiempo["promedio_ms"],
                "Desviación Estándar (ms)": metricas_tiempo["desviacion_estandar_ms"],
                "Memoria GPU (MB)": metricas_memoria["memoria_mb"],
                "Parámetros (Millones)": metricas_parametros["millones"]
            }
            
            resultados.append(resultado)
            
            # Mostrar resumen
            print(f"\n   RESULTADOS PARA {nombre_modelo}:")
            print(f"     Tiempo promedio: {resultado['Tiempo Promedio (ms)']} ms")
            print(f"     Desviación estándar: {resultado['Desviación Estándar (ms)']} ms")
            print(f"     Memoria GPU: {resultado['Memoria GPU (MB)']} MB")
            print(f"     Parámetros: {resultado['Parámetros (Millones)']}M")
            
            # Liberar memoria
            del modelo
            if DEVICE == "cuda":
                torch.cuda.empty_cache()
        
        except Exception as e:
            print(f"  ERROR procesando {nombre_modelo}: {str(e)}")
            continue
    
    
    # GENERAR TABLA
    if resultados:
        print("\n" + "="*70)
        print("  TABLA 5 - RESULTADOS DEL PLAN DE PRUEBAS")
        print("="*70 + "\n")
        
        df = pd.DataFrame(resultados)
        print(df.to_string(index=False))
        
        # Guardar resultados
        os.makedirs("outputs", exist_ok=True)
        
        # CSV para análisis
        df.to_csv("outputs/tabla5_resultados_pruebas.csv", index=False)
        print(f"\nTabla guardada en: outputs/tabla5_resultados_pruebas.csv")
        
        # JSON para referencia
        with open("outputs/resultados_detallados.json", "w") as f:
            json.dump(resultados, f, indent=2)
        print(f" Detalles guardados en: outputs/resultados_detallados.json")
        
        
        for _, fila in df.iterrows():
            print(f"║ {fila['Modelo']:<17} │ {fila['Tiempo Promedio (ms)']:>7} │ "
                  f"{fila['Desviación Estándar (ms)']:>7} │ {fila['Memoria GPU (MB)']:>7} │ "
                  f"{fila['Parámetros (Millones)']:>7} ║")
        
        print("\nPlan de pruebas completado exitosamente")
    
    else:
        print("\n No se generaron resultados. Verifica las rutas de los checkpoints.")


# EJECUTAR

if __name__ == "__main__":
    ejecutar_plan_pruebas()