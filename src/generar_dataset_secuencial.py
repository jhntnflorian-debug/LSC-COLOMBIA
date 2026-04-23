"""
Generador de Dataset Secuencial (Landmarks Holistic).

Lee las imágenes del dataset LSC70, extrae los 1,662 puntos clave usando 
MediaPipe Holistic y los agrupa en secuencias temporales para el Transformer.
"""

import os
import glob
import numpy as np
import cv2
import tqdm
from src.vision.holistic import HolisticExtractor
from config import LSC70_RAW_PATH, DATASETS_DIR

# Configuración
OUT_DIR = os.path.join(DATASETS_DIR, "LSC70_SEQUENTIAL")
SEQUENCE_LENGTH = 30  
TARGET_CLASSES = ["HOLA", "BUENAS", "TARDES", "NOCHES", "NOMBRE"]

def generar_dataset_secuencial():
    os.makedirs(OUT_DIR, exist_ok=True)
    extractor = HolisticExtractor()
    
    pattern = os.path.join(LSC70_RAW_PATH, "**", "Per*", "*", "*.jpg")
    print(f"[INFO] Buscando imágenes con patrón: {pattern}")
    all_images = glob.glob(pattern, recursive=True)
    
    if not all_images:
        print(f"[ERROR] No se encontraron imágenes en {LSC70_RAW_PATH}")
        return

    sequences = {}
    for img_path in all_images:
        parts = img_path.split(os.sep)
        clase = parts[-2].upper()
        
        if clase not in TARGET_CLASSES:
            continue
            
        persona = parts[-3]
        key = (persona, clase)
        if key not in sequences:
            sequences[key] = []
        sequences[key].append(img_path)

    print(f"[INFO] Procesando {len(sequences)} secuencias...")

    for (persona, clase), img_paths in tqdm.tqdm(sequences.items()):
        img_paths.sort()
        keypoints_seq = []
        for img_path in img_paths:
            frame = cv2.imread(img_path)
            if frame is None: continue
            _, kp = extractor.process_frame(frame)
            keypoints_seq.append(kp)
        
        if not keypoints_seq: continue
        
        # Guardar con formato limpio: Persona_CLASE.npy
        out_filename = f"{persona}_{clase}.npy"
        out_path = os.path.join(OUT_DIR, out_filename)
        np.save(out_path, np.array(keypoints_seq))

    extractor.close()
    print(f"[OK] Dataset secuencial generado en: {OUT_DIR}")

if __name__ == "__main__":
    generar_dataset_secuencial()
