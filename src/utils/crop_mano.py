"""
Recorte cuadrado mano+antebrazo desde detecciones de MediaPipe HandLandmarker.

Mismo crop que usa el dataset pre-procesado LSC70_HAND_CROPS, para que
entrenamiento e inferencia en vivo vean exactamente la misma region.
"""

from typing import Iterable, Optional, Tuple

import numpy as np


EXPAND_LATERAL = 0.25   # +25% a cada lado
EXPAND_ARRIBA  = 0.20   # +20% hacia arriba
EXPAND_ABAJO   = 0.80   # +80% hacia abajo (captura antebrazo)


def _collect_xy(hand_landmarks_list, img_w: int, img_h: int):
    xs, ys = [], []
    if hand_landmarks_list is None:
        return xs, ys

    # Normalizar: queremos una lista de manos. 
    # En Holistic, results.right_hand_landmarks es un solo objeto con .landmark.
    # En HandLandmarker (Task API), results.hand_landmarks ya es una lista de manos.
    if hasattr(hand_landmarks_list, 'landmark'):
        hands = [hand_landmarks_list]
    else:
        # Asumimos que es una lista de manos
        hands = hand_landmarks_list

    for hand in hands:
        if hand is None:
            continue
        # Cada mano puede ser un objeto con .landmark (Mediapipe) o una lista de puntos
        points = hand.landmark if hasattr(hand, 'landmark') else hand
        for lm in points:
            xs.append(float(lm.x) * img_w)
            ys.append(float(lm.y) * img_h)
    return xs, ys


def bbox_manos_antebrazo(
    hand_landmarks_list: Iterable,
    img_w: int,
    img_h: int,
    expand_lateral: float = EXPAND_LATERAL,
    expand_arriba:  float = EXPAND_ARRIBA,
    expand_abajo:   float = EXPAND_ABAJO,
) -> Optional[Tuple[int, int, int, int]]:
    xs, ys = _collect_xy(hand_landmarks_list, img_w, img_h)
    if not xs:
        return None

    x1, x2 = min(xs), max(xs)
    y1, y2 = min(ys), max(ys)
    w = max(1.0, x2 - x1)
    h = max(1.0, y2 - y1)

    x1e = x1 - w * expand_lateral
    x2e = x2 + w * expand_lateral
    y1e = y1 - h * expand_arriba
    y2e = y2 + h * expand_abajo

    # Cuadrado centrado en el centro de la bbox expandida
    cx, cy = (x1e + x2e) / 2, (y1e + y2e) / 2
    side   = max(x2e - x1e, y2e - y1e)
    half   = side / 2
    x1f, x2f = cx - half, cx + half
    y1f, y2f = cy - half, cy + half

    x1f = max(0, int(round(x1f)))
    y1f = max(0, int(round(y1f)))
    x2f = min(img_w, int(round(x2f)))
    y2f = min(img_h, int(round(y2f)))

    if x2f - x1f < 16 or y2f - y1f < 16:
        return None
    return (x1f, y1f, x2f, y2f)


def recortar_crop(
    img_bgr: np.ndarray,
    hand_landmarks_list: Iterable,
    out_size: int = 224,
    **kwargs,
) -> Optional[np.ndarray]:
    """Devuelve un crop cuadrado BGR (out_size, out_size) o None."""
    import cv2

    if img_bgr is None or img_bgr.size == 0:
        return None
    h, w = img_bgr.shape[:2]
    bbox = bbox_manos_antebrazo(hand_landmarks_list, w, h, **kwargs)
    if bbox is None:
        return None
    return recortar_desde_bbox(img_bgr, bbox, out_size=out_size)


def recortar_desde_bbox(
    img_bgr: np.ndarray,
    bbox: Tuple[int, int, int, int],
    out_size: int = 224,
) -> Optional[np.ndarray]:
    """Crop a partir de un bbox ya calculado (ej. proveniente de HandTracker)."""
    import cv2

    if img_bgr is None or img_bgr.size == 0 or bbox is None:
        return None
    x1, y1, x2, y2 = bbox
    if x2 - x1 < 16 or y2 - y1 < 16:
        return None
    crop = img_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    return cv2.resize(crop, (out_size, out_size), interpolation=cv2.INTER_AREA)
