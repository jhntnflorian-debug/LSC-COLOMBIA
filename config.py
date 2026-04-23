"""
Configuracion central del proyecto LSC (Lengua de Senas Colombiana).

Carga variables desde .env y expone rutas, hiperparametros y opciones
de camara/TTS. Todas las rutas relativas se anclan a PROJECT_ROOT.
"""

import os
import torch

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))


def _load_dotenv(path: str) -> None:
    """Parser .env minimo: KEY=VALUE, ignora comentarios, respeta os.environ."""
    if not os.path.exists(path):
        return
    try:
        with open(path, "r", encoding="utf-8") as f:
            for raw in f:
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, _, value = line.partition("=")
                key = key.strip()
                value = value.strip().strip('"').strip("'")
                os.environ.setdefault(key, value)
    except Exception as e:
        print(f"  [config] Aviso: no se pudo leer .env ({e})")


_load_dotenv(os.path.join(PROJECT_ROOT, ".env"))


def _env_path(var: str, default: str) -> str:
    value = os.environ.get(var, default)
    if not os.path.isabs(value):
        value = os.path.join(PROJECT_ROOT, value)
    return value


def _env_int(var: str, default: int) -> int:
    try:
        return int(os.environ.get(var, str(default)))
    except (TypeError, ValueError):
        return default


def _env_float(var: str, default: float) -> float:
    try:
        return float(os.environ.get(var, str(default)))
    except (TypeError, ValueError):
        return default


# ─── Rutas de datos ────────────────────────────────────────────────
DATASETS_DIR = _env_path("LSC_DATASETS_DIR", "datasets")

# Dataset crudo (frames completos, cara censurada). Input de src/preprocesar.py.
LSC70_RAW_PATH = _env_path(
    "LSC70_RAW_PATH",
    os.path.join("datasets", "LSC70", "LSC70ANH", "LSC70", "LSC70", "LSC70W"),
)

# Dataset limpio (crops mano+antebrazo 224 + CLAHE). Output de preprocesar; input
# de entrenamiento/evaluacion. Ejecuta `python -m src.preprocesar` para generarlo.
LSC70_PATH = _env_path(
    "LSC70_PATH",
    os.path.join("datasets", "LSC70_CLEAN"),
)

# ─── Rutas de salida ───────────────────────────────────────────────
MODELOS_DIR    = _env_path("LSC_MODELOS_DIR",    "modelos_guardados")
RESULTADOS_DIR = _env_path("LSC_RESULTADOS_DIR", "resultados")
os.makedirs(MODELOS_DIR,    exist_ok=True)
os.makedirs(RESULTADOS_DIR, exist_ok=True)

# ─── Modelos MediaPipe ─────────────────────────────────────────────
HAND_LANDMARKER_PATH = _env_path("HAND_LANDMARKER_PATH", "hand_landmarker.task")
FACE_DETECTOR_PATH   = _env_path("FACE_DETECTOR_PATH",   "face_detector.task")

# ─── Dispositivo ───────────────────────────────────────────────────
_device_override = os.environ.get("LSC_DEVICE", "").strip().lower()
if _device_override in ("cuda", "gpu") and torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif _device_override == "cpu":
    DEVICE = torch.device("cpu")
else:
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ─── Camara / TTS / estabilidad ────────────────────────────────────
CAMERA_INDEX      = _env_int("CAMERA_INDEX",     0)
UMBRAL_CONFIANZA  = _env_float("UMBRAL_CONFIANZA", 0.70)
FRAMES_ESTABLES   = _env_int("FRAMES_ESTABLES",  10)
COOLDOWN_TTS_SEG  = _env_float("COOLDOWN_TTS_SEG", 1.5)
TTS_RATE          = _env_int("TTS_RATE",         160)

# ─── MediaPipe Holistic (Pro SOTA) ─────────────────────────────────
MIN_DETECTION_CONFIDENCE = _env_float("MIN_DETECTION_CONFIDENCE", 0.5)
MIN_TRACKING_CONFIDENCE  = _env_float("MIN_TRACKING_CONFIDENCE",  0.5)
HOLISTIC_MODEL_COMPLEXITY = _env_int("HOLISTIC_MODEL_COMPLEXITY", 1) # 0, 1 o 2
ADAPTIVE_PREPROCESS      = os.environ.get("ADAPTIVE_PREPROCESS", "True").lower() == "true"
HOLISTIC_VECTOR_SIZE     = 1662   # pose(132) + face(1404) + LH(63) + RH(63)
SEQUENCE_LENGTH          = _env_int("SEQUENCE_LENGTH", 30)  # palabras=6f, letras/numeros=12f, SOTA=30f
UMBRAL_CORTE             = _env_float("UMBRAL_CORTE", 0.92)  # umbral softmax para aceptar prediccion
STABILIZER_WINDOW        = _env_int("STABILIZER_WINDOW", 5)
STABILIZER_THRESHOLD     = _env_float("STABILIZER_THRESHOLD", 0.60)

# ─── General ───────────────────────────────────────────────────────
SEED              = _env_int("SEED",        42)
PRINT_EVERY       = _env_int("PRINT_EVERY", 5)
CONTEXTO_DEFAULT  = os.environ.get("CONTEXTO_DEFAULT", "saludos")


def resumen():
    print("=" * 60)
    print("  CONFIGURACION LSC PRO SOTA")
    print("=" * 60)
    print(f"  Dispositivo:       {DEVICE}")
    print(f"  Datasets:          {DATASETS_DIR}")
    print(f"  LSC70 crudo:       {LSC70_RAW_PATH}")
    print(f"  Modelos:           {MODELOS_DIR}")
    print(f"  Resultados:        {RESULTADOS_DIR}")
    print(f"  Transformer:       {HOLISTIC_VECTOR_SIZE} landmarks, {SEQUENCE_LENGTH} frames")
    print(f"  Camara idx={CAMERA_INDEX} umbral={UMBRAL_CONFIANZA}")
    print("=" * 60)


if __name__ == "__main__":
    resumen()
