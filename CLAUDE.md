# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Sistema de Reconocimiento de Lengua de Señas Colombiana (LSC), versión **Pro SOTA**.
Pipeline multimodal: MediaPipe Holistic → Transformer temporal → Google Gemini (glosas → frase en español) → Microsoft Edge‑TTS (voz neuronal). `main_ia_avanzada.py` orquesta cámara, inferencia y UI.

Ver también `DOCUMENTACION_LSC.md`. La etapa anterior (MobileNetV3 por frame + crops de mano) fue reemplazada por la pipeline secuencial; `iniciar_sistema.py` es el lanzador maestro.

## Environment Setup

```bash
# Activar venv (Windows)
source venv_lsc/Scripts/activate
pip install -r requirements.txt
```

Python 3.10+ | torch 2.3+ | mediapipe 0.10.20+ | opencv 4.10+. GPU (CUDA) recomendada para 30 FPS.
NO instalar `opencv-contrib-python` junto con `opencv-python`.

Copiar `.env.example` → `.env` y poner `GEMINI_API_KEY=...`. Sin la key, el LLM hace fallback a glosas concatenadas; sin `edge-tts`/`pygame`, el TTS imprime el texto en vez de hablarlo.

## Common Commands

```bash
# Ver configuracion activa (rutas, device, vector/seq lengths)
python config.py

# Lanzador maestro: genera dataset si falta, entrena si falta, arranca camara
python iniciar_sistema.py

# PASO 1 — Extraer landmarks Holistic de LSC70 crudo a secuencias .npy
# Salida: datasets/LSC70_SEQUENTIAL/<Per>_<CLASE>.npy (N frames x 1662 dims)
python -m src.generar_dataset_secuencial

# PASO 2 — Entrenar el Transformer sobre las secuencias
python -m src.entrenar_secuencial                              # 100 epochs default
python -m src.entrenar_secuencial --epochs 50 --batch-size 32 --lr 1e-4

# PASO 3 — Inferencia en vivo (Transformer + Gemini + Edge-TTS)
python main_ia_avanzada.py
python main_ia_avanzada.py --contexto saludos --camera 1

# Teclas en la ventana: q=salir, c=limpiar frase actual

# Sanity check del extractor Holistic (dibuja landmarks)
# (no hay script dedicado; instanciar HolisticExtractor desde src.vision.holistic)
```

## Architecture

### Entrada: MediaPipe Holistic (vector de 1662 dims)

`src/vision/holistic.py::HolisticExtractor` produce en cada frame un vector consistente concatenando:
- **Pose**: 33 landmarks × (x,y,z,visibility) = 132
- **Face**: 468 landmarks × (x,y,z) = 1404 (`refine_face_landmarks=False`)
- **Left/Right hand**: 21 landmarks × (x,y,z) × 2 = 126

Total **1662** (`HOLISTIC_VECTOR_SIZE` en `config.py`). Si falta un grupo, se rellena con ceros para mantener la dimensión.

### Generación del dataset secuencial (`src/generar_dataset_secuencial.py`)

- Lee todas las imágenes de `LSC70_RAW_PATH` con patrón `**/Per*/<CLASE>/*.jpg`.
- Agrupa por `(persona, clase)` y ordena los frames por nombre para preservar el orden temporal.
- Extrae el vector de 1662 por frame y guarda la secuencia completa como `datasets/LSC70_SEQUENTIAL/<Per>_<CLASE>.npy` (shape `[N_frames, 1662]`). El padding/truncado a `SEQUENCE_LENGTH=30` se hace al cargar, no aquí.

### Modelo: Transformer Encoder (`src/modelo_secuencial.py`)

`SignLanguageTransformer`:
- Embedding `Linear(1662 → d_model=256) + LayerNorm + GELU + Dropout`.
- `PositionalEncoding` sinusoidal (max_len 5000).
- `TransformerEncoder` con `num_layers=4`, `nhead=8`, `dim_feedforward=1024`, `dropout=0.3`, `activation='gelu'`, `batch_first=True`.
- **Global Average Pooling** sobre la dimensión temporal → `Linear(d → d/2) → GELU → Dropout → Linear(d/2 → num_classes)`.

### Entrenamiento (`src/entrenar_secuencial.py`)

- `SequentialDataset` carga los `.npy`, recorta o hace zero-pad a `sequence_length=30` y deriva la clase del sufijo del filename (`<Per>_<CLASE>.npy` → `CLASE`).
- Split estratificado 80/20 con `train_test_split(random_state=SEED)` — **no** es split por persona (considerar si se añade leakage-check).
- Augmentations en training: ruido gaussiano σ=0.005, escalado ×[0.9,1.1], traslación ±0.05 sobre los landmarks.
- `CrossEntropyLoss` + `Adam(lr=1e-4)`. Guarda el mejor val_acc en `modelos_guardados/mejor_modelo_<CONTEXTO_DEFAULT>_seq.pth` y `clases_<CONTEXTO_DEFAULT>.json`.

### Inferencia en vivo (`main_ia_avanzada.py`)

Loop principal por frame:

1. `cv2.VideoCapture` → `flip` horizontal (espejo) → `HolisticExtractor.process_frame(frame)` devuelve `(results, keypoints)`.
2. **Gating por manos**: solo se hace `append` al buffer (`deque(maxlen=30)`) si `left_hand_landmarks or right_hand_landmarks`; si no hay manos, se `popleft` gradualmente para drenar ruido.
3. Cuando el buffer llega a 30 frames se corre el Transformer. `UMBRAL_CORTE = 0.92` — por debajo no se alimenta el estabilizador (`raw_idx = None`).
4. `SignStabilizer` (ventana 8, umbral 0.7) exige que una clase cope la ventana antes de emitir `stable_idx`.
5. `PhraseBufferAvanzado` acumula glosas, evita duplicados consecutivos y marca `should_flush()` tras `gap_seconds=2.5` sin detecciones.
6. Al hacer flush, `AsyncLLMProcessor` manda las glosas al LLM en un `threading.Thread` + `asyncio.run_coroutine_threadsafe` sobre un event loop vivo en un hilo separado; al volver la oración se encola en `tts_motor.hablar_async()`.
7. UI: `draw_styled_landmarks` pinta landmarks; `renderizar_texto_bonito` (PIL + TrueType) superpone glosas y la frase final con fondo redondeado semi‑transparente. Barra de confianza arriba‑izquierda.

LLM y TTS son **opcionales**: ambos módulos tienen fallbacks si faltan deps o API key.

### Módulos de apoyo

- `src/utils/llm_frases.py` — `LLMFrases` envuelve `google-genai` (`gemini-2.0-flash`, temp 0.2, `system_instruction` de intérprete LSC). `construir_frase_async(glosas)` corre `generate_content` en un executor. Fallback: `" ".join(glosas).capitalize() + "."`.
- `src/utils/tts_moderno.py` — `TTSModerno` usa `edge-tts` (voz `es-CO-GonzaloNeural` por defecto) + `pygame.mixer` en un hilo worker que drena una `queue.Queue`. Genera MP3 temporal por texto, lo reproduce y lo borra.
- `src/utils/ui_moderna.py` — render PIL con antialiasing, cargando `arialbd.ttf` en Windows / `DejaVuSans-Bold.ttf` en Linux.
- `src/vision/visualization.py` — helper `draw_styled_landmarks` (estilo minimalista blanco/gris).

## Configuración (`config.py`)

Hiperparámetros y rutas centralizadas; overrides vía `.env` (ver `.env.example`). Claves relevantes:
- `LSC70_RAW_PATH` (input crudo), `LSC_DATASETS_DIR` (raíz datasets), `MODELOS_DIR`, `RESULTADOS_DIR`.
- `DEVICE` (auto cuda/cpu; `LSC_DEVICE=cpu|cuda` fuerza).
- `CAMERA_INDEX`, `UMBRAL_CONFIANZA`, `FRAMES_ESTABLES`, `COOLDOWN_TTS_SEG`, `TTS_RATE`.
- `MIN_DETECTION_CONFIDENCE`, `MIN_TRACKING_CONFIDENCE` (Holistic).
- `HOLISTIC_VECTOR_SIZE=1662`, `SEQUENCE_LENGTH=30` — si cambias estos, hay que regenerar el dataset y reentrenar; `UMBRAL_CORTE=0.92` está **hardcoded** en `main_ia_avanzada.py`.
- `CONTEXTO_DEFAULT = "saludos"` en `config.py` pero `src/contextos.py` lo **reasigna** a `"lsc70_full"` (47 clases). El que vale en runtime es el de `src.contextos`.

## Contextos (`src/contextos.py`)

- `saludos`: `HOLA, BUENAS, TARDES, NOCHES, NOMBRE` (5 clases).
- `lsc70_full`: 47 clases — números (1, 4–10), alfabeto (A–Z más `NN`), palabras (`ANNOS, BUENAS, DIAS, GUSTAR, HOLA, LICOR, MIL, MILLON, NOCHES, NOMBRE, TARDES, YO`).
- `TRADUCCIONES_TTS` mapea glosas a frases pronunciables (`NOCHES → "Buenas noches"`).
- `rutas_de(contexto)` devuelve paths de modelo/clases/reportes. Ojo: el entrenador guarda como `mejor_modelo_<contexto>_seq.pth` mientras `rutas_de` retorna `mejor_modelo_<contexto>.pth`; el cargador en `main_ia_avanzada.py` hace `.replace(".pth", "_seq.pth")`.

Para añadir un contexto: agregar entrada a `CONTEXTOS` y a `TRADUCCIONES_TTS`, regenerar secuencias si el set de clases cambia (el generador guarda todas las clases del crudo; el entrenador filtra por las del contexto).

## Estructura

```
.
├── config.py                         # Rutas + hiperparametros + carga .env
├── iniciar_sistema.py                # Lanzador: dataset -> entrenar -> live
├── main_ia_avanzada.py               # Pipeline en vivo (Transformer + LLM + TTS)
├── src/
│   ├── contextos.py                  # CONTEXTOS + TRADUCCIONES_TTS + rutas_de()
│   ├── generar_dataset_secuencial.py # LSC70 crudo -> .npy de landmarks
│   ├── modelo_secuencial.py          # SignLanguageTransformer
│   ├── entrenar_secuencial.py        # Loop de entrenamiento + augmentations
│   ├── utils/
│   │   ├── clahe.py, crop_mano.py,
│   │   ├── hand_tracker.py           # (legado Fase 1; no usado por la pipeline SOTA)
│   │   ├── data_utils.py             # load_sequence_data (formato alternativo)
│   │   ├── llm_frases.py             # Wrapper Gemini
│   │   ├── tts_moderno.py            # edge-tts + pygame worker
│   │   ├── ui_moderna.py             # PIL text rendering
│   │   ├── metricas.py, visualizacion.py
│   └── vision/
│       ├── holistic.py               # HolisticExtractor (vector 1662)
│       └── visualization.py          # draw_styled_landmarks
├── datasets/
│   ├── LSC70/LSC70ANH/LSC70/LSC70/   # Crudo (frames, cara censurada)
│   │   └── LSC70W/Per01..Per70/<CLASE>/*.jpg
│   └── LSC70_SEQUENTIAL/             # Generado: <Per>_<CLASE>.npy
├── modelos_guardados/                # mejor_modelo_*_seq.pth + clases_*.json
├── resultados/                       # Reportes/curvas (cuando se generen)
├── hand_landmarker.task, face_detector.task, holistic_landmarker.task
└── venv_lsc/
```

## Pitfalls conocidos

- **Split 80/20 aleatorio, no por persona**: el entrenador actual estratifica por clase pero mezcla personas entre train/val → posible leakage. Si importa (p. ej. para reportar métricas reales), cambiar a split por `Per*`.
- **`HolisticExtractor` se instancia globalmente dos veces** si se ejecuta `tts_motor` al importar `src.utils.tts_moderno` — esto arranca el worker aunque solo quieras entrenar. No es bug, solo costo de arranque.
- **`UMBRAL_CORTE=0.92` hardcoded** en `main_ia_avanzada.py` y ajeno a `UMBRAL_CONFIANZA` de `config.py`. Si quieres parametrizarlo, tócalo ahí.
- **`CONTEXTO_DEFAULT` duplicado**: `config.py` dice `"saludos"`, `src/contextos.py` dice `"lsc70_full"`. El valor efectivo depende de qué import gana; por convención usa `from src.contextos import CONTEXTO_DEFAULT`.
- **`refine_face_landmarks=False`** es obligatorio para mantener face=468; si alguien lo activa, el vector pasa a 478×3 y el modelo se rompe.
