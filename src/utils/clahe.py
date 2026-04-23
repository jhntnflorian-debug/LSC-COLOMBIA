"""
Normalizacion de iluminacion via CLAHE sobre el canal L de Lab.

Se aplica al crop final 224x224 (no al frame completo) para que la rejilla
de tiles actue sobre la region que realmente ve el modelo. Mismo preproceso
en entrenamiento (src/preprocesar.py) y en inferencia (predecir*.py).
"""

import cv2
import numpy as np
from typing import Optional

_CLIP_LIMIT = 2.5
_TILE_GRID  = (8, 8)
_clahe = cv2.createCLAHE(clipLimit=_CLIP_LIMIT, tileGridSize=_TILE_GRID)

def aplicar_clahe(img_bgr: np.ndarray) -> Optional[np.ndarray]:
    """Aplica CLAHE al canal L para normalizar iluminacion local."""
    if img_bgr is None or img_bgr.size == 0:
        return None
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l_eq = _clahe.apply(l)
    lab_eq = cv2.merge([l_eq, a, b])
    return cv2.cvtColor(lab_eq, cv2.COLOR_LAB2BGR)

def ajustar_gamma(image: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    """Ajusta el brillo de la imagen mediante correccion Gamma."""
    inv_gamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** inv_gamma) * 255
                      for i in np.arange(0, 256)]).astype("uint8")
    return cv2.LUT(image, table)

def preprocesar_para_lsc(frame: np.ndarray) -> np.ndarray:
    """
    Pipeline de preprocesamiento para entornos no controlados:
    1. Ajuste de brillo promedio (Auto-Gamma).
    2. CLAHE para contraste adaptativo.
    3. Filtro Bilateral para reducir ruido en fondo preservando bordes de manos.
    """
    if frame is None: return None
    
    # 1. Auto-Gamma basado en luminosidad media
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    brillo_medio = np.mean(gray)
    
    if brillo_medio < 80: # Muy oscuro
        frame = ajustar_gamma(frame, gamma=1.5)
    elif brillo_medio > 180: # Muy brillante
        frame = ajustar_gamma(frame, gamma=0.7)
    
    # 2. CLAHE para detalles en sombras
    frame = aplicar_clahe(frame)
    
    # 3. Suavizado suave que respeta bordes (mejor que GaussianBlur para manos)
    # d=5, sigmaColor=75, sigmaSpace=75 es un balance standard
    frame = cv2.bilateralFilter(frame, 5, 60, 60)
    
    return frame
