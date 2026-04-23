"""
Normalizacion de iluminacion via CLAHE sobre el canal L de Lab.

Se aplica al crop final 224x224 (no al frame completo) para que la rejilla
de tiles actue sobre la region que realmente ve el modelo. Mismo preproceso
en entrenamiento (src/preprocesar.py) y en inferencia (predecir*.py).
"""

from typing import Optional

import cv2
import numpy as np


_CLIP_LIMIT = 2.0
_TILE_GRID  = (8, 8)

_clahe = cv2.createCLAHE(clipLimit=_CLIP_LIMIT, tileGridSize=_TILE_GRID)


def aplicar_clahe(img_bgr: np.ndarray) -> Optional[np.ndarray]:
    if img_bgr is None or img_bgr.size == 0:
        return None
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l_eq = _clahe.apply(l)
    lab_eq = cv2.merge([l_eq, a, b])
    return cv2.cvtColor(lab_eq, cv2.COLOR_LAB2BGR)
