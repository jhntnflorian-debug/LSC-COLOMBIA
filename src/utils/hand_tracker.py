"""
Tracker de bbox de mano para el pipeline en vivo.

Resuelve dos problemas de MediaPipe frame-a-frame:
  1. Jitter de landmarks -> bbox oscilante -> crop inestable -> prediccion inestable.
     Suavizado EMA cuando el bbox nuevo tiene IoU alto con el previo.
  2. Perdida transitoria por oclusion, motion blur o salto rapido (<= grace_frames).
     Coasting: sigue devolviendo el bbox previo (con leve expansion) para no romper
     la continuidad visual. El caller decide si alimenta el voto durante coasting.

Estados devueltos por update():
    fresh      — deteccion nueva, sin bbox previo o IoU bajo (salto aceptado).
    smoothed   — deteccion nueva suavizada contra el bbox previo.
    coasting   — mano no detectada, pero dentro del periodo de gracia.
    lost       — sin bbox ni historia (mano realmente perdida).
"""

from typing import Iterable, Optional, Tuple

from src.utils.crop_mano import bbox_manos_antebrazo


BBox = Tuple[int, int, int, int]


def _iou(a: BBox, b: BBox) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _ema(prev: BBox, nuevo: BBox, alpha: float) -> BBox:
    # alpha = peso del bbox NUEVO; (1-alpha) = peso del previo.
    return tuple(
        int(round(alpha * n + (1.0 - alpha) * p))
        for p, n in zip(prev, nuevo)
    )  # type: ignore[return-value]


def _expandir(bbox: BBox, factor: float, img_w: int, img_h: int) -> BBox:
    x1, y1, x2, y2 = bbox
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    w = (x2 - x1) * factor
    h = (y2 - y1) * factor
    nx1 = max(0, int(round(cx - w / 2)))
    ny1 = max(0, int(round(cy - h / 2)))
    nx2 = min(img_w, int(round(cx + w / 2)))
    ny2 = min(img_h, int(round(cy + h / 2)))
    return (nx1, ny1, nx2, ny2)


class HandTracker:
    """
    Args:
        grace_frames:       Frames sin deteccion que aun devuelven bbox (coasting).
        expand_per_frame:   Crecimiento del bbox por cada frame en coasting.
        max_expand:         Tope total de expansion (factor multiplicativo).
        iou_smooth_thr:     IoU minimo entre prev y nuevo para aplicar EMA.
                            Si IoU < umbral, se considera salto: se usa nuevo tal cual.
        smooth_alpha:       Peso del bbox nuevo en la EMA (0.5 = mitad y mitad).
    """

    def __init__(self,
                 grace_frames: int = 6,
                 expand_per_frame: float = 0.10,
                 max_expand: float = 1.4,
                 iou_smooth_thr: float = 0.35,
                 smooth_alpha: float = 0.55):
        self.grace_frames     = grace_frames
        self.expand_per_frame = expand_per_frame
        self.max_expand       = max_expand
        self.iou_smooth_thr   = iou_smooth_thr
        self.smooth_alpha     = smooth_alpha

        self._prev_bbox: Optional[BBox] = None
        self._missing: int = 0
        self._status: str = "lost"

    @property
    def status(self) -> str:
        return self._status

    @property
    def missing(self) -> int:
        return self._missing

    def reset(self) -> None:
        self._prev_bbox = None
        self._missing   = 0
        self._status    = "lost"

    def update(self,
               hand_landmarks_list: Optional[Iterable],
               img_w: int,
               img_h: int) -> Tuple[Optional[BBox], str]:
        """
        Devuelve (bbox_o_None, status).

        - Con deteccion: calcula bbox. Si IoU con prev >= umbral, suaviza (smoothed);
          si no, acepta salto (fresh). Resetea contador de perdida.
        - Sin deteccion: durante grace_frames devuelve el prev expandido (coasting);
          tras eso, reset -> lost.
        """
        new_bbox: Optional[BBox] = None
        if hand_landmarks_list:
            new_bbox = bbox_manos_antebrazo(hand_landmarks_list, img_w, img_h)

        if new_bbox is not None:
            if self._prev_bbox is not None and _iou(self._prev_bbox, new_bbox) >= self.iou_smooth_thr:
                new_bbox = _ema(self._prev_bbox, new_bbox, self.smooth_alpha)
                self._status = "smoothed"
            else:
                self._status = "fresh"
            self._prev_bbox = new_bbox
            self._missing   = 0
            return new_bbox, self._status

        # No hay deteccion.
        if self._prev_bbox is None:
            self._status = "lost"
            return None, "lost"

        self._missing += 1
        if self._missing > self.grace_frames:
            self.reset()
            return None, "lost"

        factor = min(1.0 + self.expand_per_frame * self._missing, self.max_expand)
        coast_bbox = _expandir(self._prev_bbox, factor, img_w, img_h)
        self._status = "coasting"
        return coast_bbox, "coasting"
