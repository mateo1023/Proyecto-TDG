"""
preprocess.py

Script utilizado para convertir los videos originales del dataset DAiSEE
en un conjunto de imágenes listas para entrenamiento. El proceso consiste en:

1. Leer los videos del dataset según su división (Train, Validation, Test).
2. Identificar la emoción dominante de cada clip a partir de los CSV de labels.
3. Extraer un frame cada 2 segundos usando OpenCV.
4. Detectar rostros con MTCNN y recortar la región correspondiente.
5. Guardar cada recorte como imagen 224x224 en carpetas organizadas por split y emoción.
6. Registrar todas las imágenes procesadas en un archivo CSV.

Este script se ejecuta una sola vez al preparar el dataset.
"""

import argparse
import warnings
from pathlib import Path
import os
import sys
import cv2
import pandas as pd
from tqdm import tqdm
import torch
from facenet_pytorch import MTCNN
from PIL import Image
import numpy as np

warnings.filterwarnings("ignore", category=FutureWarning)

# Rutas donde están los videos, labels y donde se guardarán las imágenes.
BASE_PATH = Path(r"C:\Users\USUARIO\Documents\U\TDG\data\DAiSEE\DataSet")
LABELS_PATH = Path(r"C:\Users\USUARIO\Documents\U\TDG\data\DAiSEE\Labels")
OUTPUT_PATH = Path(r"C:\Users\USUARIO\Documents\U\TDG\data\frames")
CSV_INDEX_PATH = OUTPUT_PATH.parent / "frames_index.csv"

# Mapeo de emociones del dataset original a las etiquetas finales.
EMOTION_MAP = {
    "Boredom": "Aburrido",
    "Engagement": "Concentrado",
    "Confusion": "Confundido",
    "Frustration": "Frustrado"
}

# División estándar del dataset.
SPLIT_NAMES = ["Train", "Validation", "Test"]  

# -------- util --------
def safe_print(*args, **kwargs):
    """Imprime sin romper la barra de tqdm (usa tqdm.write)."""
    try:
        tqdm.write(" ".join(map(str, args)))
    except Exception:
        print(*args, **kwargs)

def list_dir_sample(p: Path, depth=1, max_items=20):
    """Devuelve lista corta de directorios/archivos para debug."""
    out = []
    if not p.exists():
        return out
    if depth <= 0:
        return out
    try:
        items = list(p.iterdir())[:max_items]
        for it in items:
            out.append(str(it.name))
            # no bajar más para no imprimir todo
    except Exception as e:
        out.append(f"<error listing: {e}>")
    return out

def get_dominant_emotion_from_row(row):
    """
    A partir de un registro del archivo CSV (que contiene varios puntajes)
    se selecciona la emoción con mayor valor.
    """
    scores = {emo: row[emo] for emo in EMOTION_MAP.keys() if emo in row}
    if not scores:
        return None
    dominant = max(scores, key=scores.get)
    return EMOTION_MAP[dominant]

def crop_with_padding_gray(gray_img, bbox, padding=0.20, size=224):
    """
    Recorta el rostro detectado y aplica un padding proporcional.
    Devuelve una imagen cuadrada escalada a 224x224.
    """
    h, w = gray_img.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in bbox]
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    pad_x = int(bw * padding)
    pad_y = int(bh * padding)
    xa = max(0, x1 - pad_x)
    ya = max(0, y1 - pad_y)
    xb = min(w, x2 + pad_x)
    yb = min(h, y2 + pad_y)
    crop = gray_img[ya:yb, xa:xb]
    if crop.size == 0:
        min_side = min(h, w)
        cy, cx = h//2, w//2
        half = min_side//2
        crop = gray_img[cy-half:cy+half, cx-half:cx+half]
        if crop.size == 0:
            return cv2.resize(gray_img, (size, size))
    try:
        return cv2.resize(crop, (size, size))
    except Exception:
        return cv2.resize(gray_img, (size, size))

def scan_videos(base_path: Path):
    """Busca recursivamente .avi y .mp4 dentro de base_path.
       Devuelve lista de Path y un mapping split->list[Path] (según padre que contenga split name).
    """
    video_exts = ('*.avi', '*.mp4')
    all_videos = []
    for ext in video_exts:
        all_videos.extend(list(base_path.rglob(ext)))
    # deduplicate and sort
    all_videos = sorted(set(all_videos))
    # classify by split (search parent names)
    split_map = {s: [] for s in SPLIT_NAMES}
    unassigned = []
    for p in all_videos:
        parts = [pp.name.lower() for pp in p.parents]
        assigned = False
        for s in SPLIT_NAMES:
            if s.lower() in parts:
                split_map[s].append(p)
                assigned = True
                break
        if not assigned:
            unassigned.append(p)
    return all_videos, split_map, unassigned

# -------- process single video (secuencial, MTCNN detect) --------
def process_single_clip(video_path: Path, out_dir: Path, clip_id: str, emotion: str, mtcnn, frame_size=224, padding=0.20):
    """
    Procesa un clip individual:
    - Lee el video
    - Toma un frame cada 2 segundos
    - Detecta el rostro con MTCNN
    - Guarda la imagen procesada
    """
    try:
        if not video_path.exists():
            return f"{clip_id} - video no existe: {video_path}", 0, []
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return f"{clip_id} - no se pudo abrir", 0, []
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps is None or fps <= 0:
            fps = 30.0  # fallback
        interval = max(1, int(round(fps * 2)))
        count = 0
        saved = 0
        out_dir.mkdir(parents=True, exist_ok=True)
        saved_files = []

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if count % interval == 0:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pil = Image.fromarray(rgb)
                boxes, probs = mtcnn.detect(pil)
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                if boxes is None or len(boxes) == 0:
                    fname = f"{clip_id}_{saved}_noface.jpg"
                    fp = out_dir / fname
                    cv2.imwrite(str(fp), cv2.resize(gray, (frame_size, frame_size)))
                    saved_files.append(str(fp))
                    saved += 1
                else:
                    for i, box in enumerate(boxes):
                        crop = crop_with_padding_gray(gray, box, padding=padding, size=frame_size)
                        fname = f"{clip_id}_{saved}.jpg"
                        fp = out_dir / fname
                        cv2.imwrite(str(fp), crop)
                        saved_files.append(str(fp))
                        saved += 1
            count += 1

        cap.release()
        return f"{clip_id} -> {emotion} ({saved} frames)", saved, saved_files

    except Exception as e:
        return f"{clip_id} - EXCEPTION: {e}", 0, []

def main(limit=None, no_cuda=False):
    # 1) checks
    safe_print("BASE_PATH:", BASE_PATH)
    safe_print("LABELS_PATH:", LABELS_PATH)
    if not BASE_PATH.exists():
        safe_print("ERROR: BASE_PATH no existe:", BASE_PATH)
        sys.exit(1)
    if not LABELS_PATH.exists():
        safe_print("ERROR: LABELS_PATH no existe:", LABELS_PATH)
        sys.exit(1)

    safe_print("Muestras en BASE_PATH (primeros items):", list_dir_sample(BASE_PATH, depth=1))
    safe_print("Muestras en LABELS_PATH (primeros items):", list_dir_sample(LABELS_PATH, depth=1))

    # 2) scan videos
    safe_print("\nBuscando archivos .avi/.mp4 en", BASE_PATH)
    all_videos, split_map, unassigned = scan_videos(BASE_PATH)
    safe_print(f"Total videos encontrados: {len(all_videos)}")
    for s in SPLIT_NAMES:
        safe_print(f"  {s}: {len(split_map[s])}")
    safe_print(f"  Unassigned (no contiene Train/Validation/Test en sus padres): {len(unassigned)}")
    # print algunos ejemplos
    if len(all_videos) > 0:
        safe_print("Ejemplos de videos encontrados (max 10):")
        for p in all_videos[:10]:
            safe_print("  ", str(p))
    else:
        safe_print("No se encontraron videos en:", BASE_PATH)
        safe_print("Verifica la ruta y la estructura del dataset. Lista las primeras carpetas:", list_dir_sample(BASE_PATH, depth=2))
        sys.exit(1)

    # 3) crear output folders 
    for split in SPLIT_NAMES:
        for emo in EMOTION_MAP.values():
            (OUTPUT_PATH / split / emo).mkdir(parents=True, exist_ok=True)
    safe_print("\nSe crearon/aseguraron carpetas en:", OUTPUT_PATH)

    # 4) iniciar detector MTCNN
    device = torch.device("cpu") if no_cuda or not torch.cuda.is_available() else torch.device("cuda")
    safe_print("Inicializando MTCNN en device:", device)
    mtcnn = MTCNN(keep_all=True, device=device, post_process=False)

    # 5) procesar cada split leyendo su CSV y buscando video por ClipID
    index_entries = []
    for split in SPLIT_NAMES:
        label_file = LABELS_PATH / f"{split}Labels.csv"
        if not label_file.exists():
            safe_print(f"Labels faltante para {split}: {label_file} -> se salta")
            continue

        df = pd.read_csv(label_file)
        df.columns = df.columns.str.strip()
        safe_print(f"\n Procesando {split} ({len(df)} filas)")
        tasks = []
        for _, row in df.iterrows():
            raw = str(row.get("ClipID", "")).strip()
            clip_id = raw.replace(".avi", "").replace(".mp4", "")
            emotion = get_dominant_emotion_from_row(row)
            if not emotion:
                continue
            candidate = None
            for p in split_map.get(split, []):
                if p.stem == clip_id:
                    candidate = p
                    break
            if candidate is None:
                for p in all_videos:
                    if p.stem == clip_id:
                        candidate = p
                        break
            if candidate is None:
                continue
            out_dir = OUTPUT_PATH / split / emotion
            tasks.append((candidate, out_dir, clip_id, emotion))

        safe_print(f"Tareas (videos encontrados para procesar) en {split}: {len(tasks)}")
        if len(tasks) == 0:
            safe_print(f"  >> No hay tareas para {split} (revisa que los ClipID del CSV coincidan con los nombres de archivo de video).")
            continue

        # limit for quick test
        tasks_to_run = tasks if (limit is None) else tasks[:limit]
        # barra de progreso
        with tqdm(total=len(tasks_to_run), desc=f"{split} videos", ncols=100) as pbar:
            for video_path, out_dir, clip_id, emotion in tasks_to_run:
                msg, saved_count, saved_files = process_single_clip(Path(video_path), Path(out_dir), clip_id, emotion, mtcnn)
                safe_print(msg)
                for fp in saved_files:
                    # store relative path to cwd
                    try:
                        rel = Path(fp).resolve().relative_to(Path.cwd().resolve()).as_posix()
                    except Exception:
                        rel = Path(fp).resolve().as_posix()
                    index_entries.append((rel, emotion, split))
                pbar.update(1)

    # 6) guardar CSV index
    if index_entries:
        df_idx = pd.DataFrame(index_entries, columns=["path", "label", "split"])
        CSV_INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
        df_idx.to_csv(CSV_INDEX_PATH, index=False)
        safe_print(f"\n CSV index guardado en: {CSV_INDEX_PATH} (rows: {len(df_idx)})")
    else:
        safe_print("\n No se generó ningún frame. Posibles causas:")
        safe_print("  - Los ClipID del CSV no coinciden con los nombres de archivo (stem) de los videos.")
        safe_print("  - Los videos están en otra ruta distinta de BASE_PATH.")
        safe_print("  - Permission error al leer/escribir archivos.")
        sys.exit(1)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="Procesar sólo N videos por split (útil para debug)")
    parser.add_argument("--no-cuda", action="store_true", help="Forzar uso de CPU")
    args = parser.parse_args()
    main(limit=args.limit, no_cuda=args.no_cuda)
