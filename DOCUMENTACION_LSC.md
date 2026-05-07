# 🤟 Sistema LSC Recognition Pro SOTA (Versión 2.0)

> **Reconocimiento de Lenguaje de Señas Colombiano** — Sistema de alto rendimiento que integra visión artificial, Transformers y LLMs para traducción en tiempo real de señas a voz.

---

## 📑 Tabla de Contenidos

1. [Descripción General](#-descripción-general)
2. [Arquitectura del Sistema](#-arquitectura-del-sistema)
3. [Stack Tecnológico Completo](#-stack-tecnológico-completo)
4. [Estructura del Proyecto](#-estructura-del-proyecto)
5. [Descripción Detallada de Cada Archivo](#-descripción-detallada-de-cada-archivo)
6. [Pipeline de Datos](#-pipeline-de-datos)
7. [Modelo Transformer — Arquitectura](#-modelo-transformer--arquitectura)
8. [Algoritmos y Técnicas Clave](#-algoritmos-y-técnicas-clave)
9. [Configuración y Variables de Entorno](#-configuración-y-variables-de-entorno)
10. [Guía de Uso](#-guía-de-uso)
11. [Requisitos de Hardware y Software](#-requisitos-de-hardware-y-software)

---

## 🎯 Descripción General

Este sistema traduce señas del **Lenguaje de Señas Colombiano (LSC)** a texto y voz en tiempo real. El pipeline completo:

1. **Captura** video de la cámara web.
2. **Extrae** 1,662 puntos clave del cuerpo usando MediaPipe Holistic.
3. **Clasifica** secuencias temporales de 30 frames con un Transformer Encoder.
4. **Genera** oraciones naturales a partir de las glosas detectadas usando Google Gemini.
5. **Sintetiza** voz neuronal con Microsoft Edge-TTS.

---

## 🏗️ Arquitectura del Sistema

```
┌──────────────┐    ┌───────────────────┐    ┌──────────────────┐    ┌───────────────┐
│   Cámara     │───▶│ MediaPipe Holistic │───▶│ Transformer      │───▶│ Google Gemini │
│   (OpenCV)   │    │ 1,662 landmarks   │    │ Encoder (SOTA)   │    │ 2.5 Pro       │
└──────────────┘    └───────────────────┘    └──────────────────┘    └───────┬───────┘
                           │                         │                      │
                    Preprocesamiento          Clasificación de         Glosas → Español
                    CLAHE + Bilateral         ventanas de 30f          natural fluido
                                                     │                      │
                                              ┌──────▼──────┐        ┌──────▼───────┐
                                              │ Estabilizador│        │ Edge-TTS     │
                                              │ de Voto      │        │ Voz Neuronal │
                                              └─────────────┘        └──────────────┘
```

### Flujo de Procesamiento

| Etapa | Tecnología | Entrada | Salida |
|-------|-----------|---------|--------|
| 1. Captura | OpenCV `VideoCapture` | Stream de cámara | Frames BGR |
| 2. Preprocesamiento | CLAHE + Bilateral Filter | Frame BGR | Frame normalizado |
| 3. Extracción | MediaPipe Holistic | Frame RGB | Vector 1,662D |
| 4. Buffering | `deque(maxlen=30)` | Vectores frame-a-frame | Secuencia `[30, 1662]` |
| 5. Inferencia | `SignLanguageTransformer` | Tensor `[1, 30, 1662]` | Logits `[1, N_clases]` |
| 6. Estabilización | `SignStabilizer` (voto mayoritario) | Predicciones ruidosas | Predicción estable |
| 7. Acumulación | `PhraseBufferAvanzado` | Glosas individuales | Lista de glosas |
| 8. LLM | Google Gemini 2.5 Pro | Lista de glosas | Oración en español |
| 9. TTS | Edge-TTS + Pygame | Texto en español | Audio MP3 |
| 10. UI | PIL + OpenCV | Frame + textos | Interfaz final |

---

## 🔧 Stack Tecnológico Completo

### Librerías Python — Core

| Librería | Versión Mín. | Uso en el Proyecto |
|----------|-------------|-------------------|
| `torch` | ≥2.3.0 | Framework de deep learning. Define y entrena el Transformer. Inferencia en GPU/CPU. |
| `torchvision` | ≥0.18.0 | Utilidades de PyTorch para visión (dependencia de torch). |
| `numpy` | ≥1.26.0 | Manipulación de arrays numéricos. Almacena landmarks como `.npy`. Operaciones vectoriales. |
| `scikit-learn` | ≥1.4.0 | `GroupShuffleSplit` para split por persona, `classification_report`, `confusion_matrix`. |

### Librerías Python — Visión Artificial

| Librería | Versión Mín. | Uso en el Proyecto |
|----------|-------------|-------------------|
| `opencv-python` | ≥4.10.0 | Captura de cámara, conversión de color (BGR↔RGB↔LAB), CLAHE, filtro bilateral, resize, flip, ventana de visualización. |
| `mediapipe` | ≥0.10.20 | **MediaPipe Holistic**: extrae 33 puntos de pose, 468 del rostro, 21 por mano. Total: 1,662 valores. |
| `Pillow` | ≥10.2.0 | Renderizado de texto con anti-aliasing, fondos semi-transparentes redondeados (PIL `ImageDraw`). |

### Librerías Python — UI y Gráficas

| Librería | Versión Mín. | Uso en el Proyecto |
|----------|-------------|-------------------|
| `matplotlib` | ≥3.8.0 | Gráficas de curvas de entrenamiento (loss/accuracy por época). Backend `Agg` (sin GUI). |
| `seaborn` | ≥0.13.0 | Heatmaps para matrices de confusión con estilo profesional. |
| `tqdm` | ≥4.66.0 | Barras de progreso durante la generación del dataset secuencial. |

### Librerías Python — Audio y TTS

| Librería | Versión Mín. | Uso en el Proyecto |
|----------|-------------|-------------------|
| `edge-tts` | ≥6.1.11 | Síntesis de voz neuronal de Microsoft. Voces colombianas: `es-CO-GonzaloNeural`, `es-CO-SalomeNeural`. |
| `pygame` | ≥2.5.2 | Reproducción de audio MP3 generado por Edge-TTS sin bloquear el hilo principal. |
| `pywin32` | ≥306 | Solo Windows. Dependencia de sistema para operaciones de audio en la plataforma. |

### Librerías Python — IA Generativa

| Librería | Versión Mín. | Uso en el Proyecto |
|----------|-------------|-------------------|
| `google-genai` | ≥0.5.0 | SDK oficial de Google para Gemini. Convierte glosas sueltas en oraciones naturales en español. |
| `python-dotenv` | ≥1.0.1 | Carga de `GEMINI_API_KEY` desde archivo `.env`. |

### Librerías Estándar de Python Utilizadas

| Módulo | Uso |
|--------|-----|
| `argparse` | Parsing de argumentos CLI en scripts de entrenamiento y ejecución. |
| `asyncio` | Bucle de eventos asíncrono para llamadas no-bloqueantes al LLM y TTS. |
| `threading` | Hilos daemon para procesamiento asíncrono de LLM y reproducción de audio. |
| `collections.deque` | Buffer circular de landmarks (FIFO) con `maxlen=30`. |
| `json` | Serialización/deserialización de mapeo clase→índice. |
| `glob` | Búsqueda de archivos `.npy` y `.jpg` con patrones recursivos. |
| `re` | Extracción de identificadores de persona (`Per01`, `Per02`...) de nombres de archivo. |
| `tempfile` | Archivos temporales `.mp3` para la reproducción de TTS. |
| `queue` | Cola thread-safe para el motor TTS (productor-consumidor). |
| `os` | Gestión de rutas, variables de entorno, creación de directorios. |
| `math` | Función `log` para el Positional Encoding del Transformer. |
| `time` | Control de timeouts y gaps temporales en el phrase buffer. |
| `subprocess` | Lanzamiento del sistema principal desde `iniciar_sistema.py`. |
| `typing` | Type hints (`List`, `Optional`, `Tuple`, `Iterable`). |

### Modelos Pre-entrenados / Archivos Externos

| Archivo | Tamaño | Uso |
|---------|--------|-----|
| `hand_landmarker.task` | ~7.5 MB | Modelo MediaPipe para detección de landmarks de manos. |
| `face_detector.task` | ~225 KB | Modelo MediaPipe para detección facial. |
| `holistic_landmarker.task` | ~13 MB | Modelo MediaPipe Holistic completo. |

### APIs Externas

| Servicio | Modelo | Propósito |
|----------|--------|-----------|
| **Google Gemini** | `gemini-2.5-pro` | Transformación de glosas LSC a oraciones naturales en español. Temperatura 0.2 para respuestas controladas. |
| **Microsoft Edge-TTS** | `es-CO-GonzaloNeural` | Voz neuronal colombiana masculina. Alternativa femenina: `es-CO-SalomeNeural`. |

---

## 📁 Estructura del Proyecto

```
ENTRANAMIENTO/
├── .env                          # Variables de entorno (API keys, rutas)
├── .env.example                  # Plantilla de configuración
├── .gitignore                    # Reglas de exclusión de Git
├── config.py                     # Configuración centralizada del sistema
├── main_ia_avanzada.py           # Orquestador principal (cámara + inferencia + UI)
├── iniciar_sistema.py            # Script de inicio rápido
├── test_llm.py                   # Test de la integración con Gemini
├── requirements.txt              # Dependencias Python
├── DOCUMENTACION_LSC.md          # Esta documentación
├── CONTROL_VERSIONES.md          # Guía de Git para el proyecto
├── GEMINI.md                     # Contexto para asistentes IA
├── CLAUDE.md                     # Contexto para asistentes IA
│
├── src/                          # Código fuente principal
│   ├── __init__.py
│   ├── contextos.py              # Definición de clases LSC y contextos
│   ├── modelo_secuencial.py      # Arquitectura del Transformer
│   ├── entrenar_secuencial.py    # Pipeline de entrenamiento
│   ├── generar_dataset_secuencial.py  # Generador de secuencias .npy
│   ├── verificar_modelo.py       # Verificación rápida del modelo
│   │
│   ├── vision/                   # Módulos de visión artificial
│   │   ├── holistic.py           # Extractor MediaPipe Holistic (1,662 pts)
│   │   └── visualization.py     # Dibujado de landmarks sobre frames
│   │
│   └── utils/                    # Utilidades compartidas
│       ├── clahe.py              # Preprocesamiento CLAHE + Auto-Gamma + Bilateral
│       ├── crop_mano.py          # Recorte cuadrado mano+antebrazo
│       ├── data_utils.py         # Carga de datos de secuencias
│       ├── hand_tracker.py       # Tracking temporal de bounding box con EMA
│       ├── llm_frases.py         # Integración con Google Gemini
│       ├── metricas.py           # Accuracy, classification report, confusion matrix
│       ├── tts_moderno.py        # Motor Edge-TTS + Pygame
│       ├── ui_moderna.py         # Renderizado UI con PIL (transparencias)
│       └── visualizacion.py      # Gráficas matplotlib/seaborn
│
├── datasets/                     # Datos de entrenamiento
│   ├── LSC70/                    # Dataset crudo de imágenes
│   └── LSC70_SEQUENTIAL/         # Secuencias .npy generadas
│
├── modelos_guardados/            # Checkpoints del modelo
│   ├── mejor_modelo_saludos_seq.pth  # Modelo Transformer entrenado (~38 MB)
│   └── clases_saludos.json       # Mapeo clase→índice
│
└── resultados/                   # Outputs de evaluación
    ├── curvas_saludos.png         # Gráficas loss/accuracy
    ├── matriz_confusion_saludos.png
    └── reporte_saludos.txt        # Classification report
```

---

## 📄 Descripción Detallada de Cada Archivo

### `config.py` — Configuración Centralizada
- Carga automática de `.env` con parser propio (sin dependencia de `dotenv` en runtime).
- Expone rutas, hiperparámetros, umbrales y opciones de cámara/TTS como constantes.
- Auto-detección de GPU (`torch.cuda.is_available()`).
- Constantes clave: `HOLISTIC_VECTOR_SIZE=1662`, `SEQUENCE_LENGTH=30`, `UMBRAL_CORTE=0.92`.

### `main_ia_avanzada.py` — Orquestador Principal
Contiene 4 clases internas:
- **`PhraseBufferAvanzado`**: Acumula glosas, evita repeticiones, dispara flush tras 4s de inactividad.
- **`SignStabilizer`**: Voto mayoritario en ventana deslizante (5 frames, umbral 60%).
- **`AsyncLLMProcessor`**: Procesamiento asíncrono del LLM y TTS en hilo separado.
- **`cargar_modelo_pro()`**: Auto-detecta `d_model` del checkpoint para evitar mismatch.

### `src/modelo_secuencial.py` — Arquitectura Transformer
- **`PositionalEncoding`**: Codificación sinusoidal estándar.
- **`SignLanguageTransformer`**: Transformer con atención especializada:
  - Split del vector 1662 en Pose+Face (1536) y Manos (126).
  - Proyectores separados con LayerNorm + GELU.
  - Fusión + 6 capas de TransformerEncoder.
  - Token CLS para clasificación.
  - Activación GELU, `norm_first=True`, `batch_first=True`.

### `src/entrenar_secuencial.py` — Pipeline de Entrenamiento
- **Data Augmentation**: Ruido gaussiano, escalamiento, traslación, jittering temporal.
- **Split por persona**: `GroupShuffleSplit` para evitar data leakage (personas distintas en train/val).
- **Replicate-pad**: Rellena secuencias cortas repitiendo el último frame (no ceros).
- **Optimización**: AdamW + CosineAnnealingLR + CrossEntropyLoss con label smoothing (0.05).
- **Gradient Clipping**: `clip_grad_norm_(max_norm=1.0)`.

### `src/generar_dataset_secuencial.py` — Generador de Secuencias
- Lee imágenes de `datasets/LSC70`, extrae landmarks con `HolisticExtractor`.
- Agrupa por (persona, clase), guarda como `Persona_CLASE.npy`.

### `src/vision/holistic.py` — Extractor de Landmarks
- **Normalización Pro**: Centro del pecho (media de hombros) como referencia.
- Escala basada en distancia euclidiana entre hombros.
- Todos los puntos se normalizan: `(pt - centro) / escala`.
- Vector final: Pose(132) + Face(1404) + LH(63) + RH(63) = **1,662**.

### `src/utils/clahe.py` — Preprocesamiento Adaptativo
Pipeline de 3 pasos:
1. **Auto-Gamma**: Ajusta brillo si `<80` (oscuro) o `>180` (brillante).
2. **CLAHE**: Contrast Limited Adaptive Histogram Equalization en canal L (LAB).
3. **Filtro Bilateral**: Suaviza ruido preservando bordes (`d=5, σ=60`).

### `src/utils/llm_frases.py` — Integración Gemini
- System instruction como intérprete experto de LSC.
- Llamada no-bloqueante vía `run_in_executor`.
- Fallback automático si no hay API key: concatena glosas como texto plano.

### `src/utils/tts_moderno.py` — Motor de Voz
- Patrón productor-consumidor con `queue.Queue`.
- Worker en hilo daemon que genera MP3 con Edge-TTS y reproduce con Pygame.
- Limpieza automática de archivos temporales.

### `src/utils/hand_tracker.py` — Tracking Temporal
- **EMA smoothing**: Suaviza bounding box cuando IoU > 0.35.
- **Coasting**: Mantiene bbox por `grace_frames=6` cuando se pierde detección.
- Estados: `fresh`, `smoothed`, `coasting`, `lost`.

### `src/utils/ui_moderna.py` — Renderizado UI
- Convierte frames OpenCV a PIL para texto con anti-aliasing.
- Fondos semi-transparentes con `rounded_rectangle`.
- Fuentes TrueType (Arial en Windows, DejaVuSans en Linux).
- Alpha compositing para transparencias.

---

## 🔄 Pipeline de Datos

### Fase 1: Generación del Dataset

```
Imágenes JPG (LSC70)
    │
    ▼
MediaPipe Holistic → 1,662 landmarks por imagen
    │
    ▼
Agrupación por (persona, clase)
    │
    ▼
Archivo .npy por secuencia → datasets/LSC70_SEQUENTIAL/
```

### Fase 2: Entrenamiento

```
Archivos .npy
    │
    ▼
Replicate-pad a 30 frames
    │
    ▼
GroupShuffleSplit (80/20 por persona)
    │
    ▼
Data Augmentation (ruido, escala, traslación, jitter temporal)
    │
    ▼
SignLanguageTransformer (6 capas, d_model=256/512)
    │
    ▼
AdamW + CosineAnnealing + Label Smoothing
    │
    ▼
mejor_modelo_{contexto}_seq.pth
```

### Fase 3: Inferencia en Tiempo Real

```
Cámara → CLAHE → Holistic → Buffer(30) → Transformer → Stabilizer → PhraseBuffer → Gemini → TTS
```

---

## 🧠 Modelo Transformer — Arquitectura

```
Input: [batch, 30, 1662]
         │
    ┌────┴────┐
    │ SPLIT   │
    ▼         ▼
[batch,30,1536]  [batch,30,126]
Pose+Face         Manos
    │              │
    ▼              ▼
Linear→LN→GELU   Linear→LN→GELU→Linear→LN→GELU
[batch,30,128]    [batch,30,128]
    │              │
    └──────┬───────┘
           ▼
     Concat [batch,30,256]
           │
     Fusion (Linear→LN→GELU→Dropout)
           │
     + CLS Token → [batch,31,256]
           │
     Positional Encoding (sinusoidal)
           │
     TransformerEncoder (6 capas, 8 heads)
           │
     CLS token output → [batch, 256]
           │
     Classifier (Linear→GELU→Dropout→Linear)
           │
     Output: [batch, num_classes]
```

**Hiperparámetros del modelo:**
- `input_dim`: 1,662
- `d_model`: 256 (configurable, auto-detectado del checkpoint)
- `nhead`: 8
- `num_layers`: 6
- `dim_feedforward`: 2,048
- `dropout`: 0.2
- Activación: GELU
- Pre-norm: `norm_first=True`

---

## ⚡ Algoritmos y Técnicas Clave

### 1. Normalización de Landmarks (Invarianza a Posición/Escala)
- **Centro de referencia**: Punto medio entre hombros (landmarks 11 y 12 de Pose).
- **Factor de escala**: Distancia euclidiana 3D entre hombros.
- Todos los landmarks se transforman: `(punto - centro) / escala`.

### 2. Detección de Movimiento
- Calcula desviación estándar de los landmarks de manos en la secuencia.
- Umbral de movimiento: `std > 0.005`.
- Evita clasificar frames estáticos como señas válidas.

### 3. Estabilización por Voto Mayoritario
- Ventana deslizante de 5 predicciones.
- Solo acepta si la predicción más común supera 60% de la ventana.

### 4. Cooldown Post-Detección
- Tras detectar una seña, bloquea `seq_len` frames antes de aceptar otra.
- Limpia el buffer de secuencia para evitar repeticiones inmediatas.

### 5. Data Augmentation (Entrenamiento)
- **Ruido gaussiano**: σ=0.007 sobre landmarks reales.
- **Escalamiento global**: factor ∈ [0.9, 1.1].
- **Traslación uniforme**: shift ∈ [-0.05, 0.05].
- **Jittering temporal**: re-muestreo aleatorio de frames (50% prob).

### 6. Preprocesamiento Visual (CLAHE)
- Auto-Gamma basado en luminosidad media del frame.
- CLAHE con `clipLimit=2.5`, `tileGrid=(8,8)` en canal L (espacio LAB).
- Filtro Bilateral para preservar bordes mientras reduce ruido.

---

## ⚙️ Configuración y Variables de Entorno

Todas las variables se definen en `.env` (copiar desde `.env.example`):

| Variable | Default | Descripción |
|----------|---------|-------------|
| `GEMINI_API_KEY` | — | **Requerida**. API key de Google AI Studio. |
| `LSC_DEVICE` | auto | `cuda`, `cpu` o vacío (auto-detecta GPU). |
| `CAMERA_INDEX` | 0 | Índice de la cámara web. |
| `SEQUENCE_LENGTH` | 30 | Frames por ventana de inferencia. |
| `UMBRAL_CORTE` | 0.92 | Confianza mínima (softmax) para aceptar predicción. |
| `STABILIZER_WINDOW` | 5 | Ventana del estabilizador de voto. |
| `STABILIZER_THRESHOLD` | 0.60 | % mínimo de consenso en ventana. |
| `MIN_DETECTION_CONFIDENCE` | 0.5 | Confianza mínima para MediaPipe detection. |
| `MIN_TRACKING_CONFIDENCE` | 0.5 | Confianza mínima para MediaPipe tracking. |
| `HOLISTIC_MODEL_COMPLEXITY` | 1 | Complejidad del modelo Holistic (0, 1 o 2). |
| `ADAPTIVE_PREPROCESS` | True | Activa preprocesamiento CLAHE adaptativo. |
| `SEED` | 42 | Semilla de reproducibilidad. |

---

## 🛠️ Guía de Uso

### 1. Instalación

```bash
# Crear entorno virtual
python -m venv venv_lsc
venv_lsc\Scripts\activate        # Windows
# source venv_lsc/bin/activate   # Linux/Mac

# Instalar dependencias
pip install -r requirements.txt
```

### 2. Configurar API Key

```bash
# Copiar plantilla
copy .env.example .env

# Editar .env y añadir:
GEMINI_API_KEY=tu_api_key_aqui
```

### 3. Generar Dataset Secuencial

```bash
python -m src.generar_dataset_secuencial
```

### 4. Entrenar el Modelo

```bash
python -m src.entrenar_secuencial --epochs 100
python -m src.entrenar_secuencial --epochs 50 --batch-size 16 --lr 0.0001
```

### 5. Verificar el Modelo

```bash
python -m src.verificar_modelo --n 20
```

### 6. Ejecutar en Tiempo Real

```bash
python main_ia_avanzada.py
python main_ia_avanzada.py --debug --umbral 0.85
python iniciar_sistema.py   # Inicio rápido con defaults
```

### Controles en Tiempo Real

| Tecla | Acción |
|-------|--------|
| `q` | Salir del sistema |
| `c` | Limpiar buffer de glosas y frase generada |
| `d` | Activar/desactivar modo debug (muestra top-3, confianza, movimiento) |

---

## 💻 Requisitos de Hardware y Software

### Software
- **Python**: 3.10+
- **Sistema Operativo**: Windows 10/11 (recomendado), Linux, macOS
- **CUDA**: 11.8+ (opcional, para aceleración GPU)

### Hardware Mínimo
- **CPU**: Intel i5 / AMD Ryzen 5 o superior
- **RAM**: 8 GB
- **Cámara**: Webcam USB o integrada

### Hardware Recomendado
- **GPU**: NVIDIA con ≥4 GB VRAM (GTX 1650+)
- **RAM**: 16 GB
- **Cámara**: 720p a 30 FPS mínimo

### Clases Actualmente Soportadas

**Contexto "saludos"** (5 clases):
`HOLA`, `BUENAS`, `TARDES`, `NOCHES`, `NOMBRE`

**Contexto "lsc70_full"** (47 clases):
`1, 4, 5, 6, 7, 8, 9, 10, A-Z (incluye Ñ como NN), ANNOS, BUENAS, DIAS, GUSTAR, HOLA, LICOR, MIL, MILLON, NOCHES, NOMBRE, TARDES, YO`

### Dataset

- **Fuente**: LSC70 — Dataset público de Lenguaje de Señas Colombiano.
- **Formato crudo**: Imágenes JPG organizadas por `Persona/Clase/`.
- **Formato procesado**: Arrays NumPy `.npy` con shape `[T, 1662]` donde T = frames reales.

---

*Desarrollado para el reconocimiento de alto impacto del Lenguaje de Señas Colombiano.*
*Última actualización: Abril 2026*
