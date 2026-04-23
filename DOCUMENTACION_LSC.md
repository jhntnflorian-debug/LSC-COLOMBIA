# 🤟 Sistema LSC Recognition Pro SOTA (Versión 2.0)

Este sistema representa la vanguardia en el reconocimiento del Lenguaje de Señas Colombiano (LSC), utilizando una arquitectura multimodal basada en secuencias temporales, Transformers y modelos de lenguaje de gran tamaño (LLMs).

## 🚀 Arquitectura del Sistema

El flujo de procesamiento se divide en tres etapas críticas:

1.  **Visión y Extracción (MediaPipe Holistic):**
    *   Captura 1,662 puntos clave (landmarks) que cubren la pose, el rostro y ambas manos.
    *   Este enfoque garantiza que se capture no solo la forma de la mano, sino también la expresión facial y el lenguaje corporal, vitales en el LSC.

2.  **Inferencia Secuencial (Transformer):**
    *   Analiza ventanas de **30 frames** para capturar la dinámica del movimiento.
    *   Utiliza un `SignLanguageTransformer` para clasificar las secuencias de landmarks en glosas (palabras base).

3.  **Inteligencia y Voz (Gemini + Edge-TTS):**
    *   **Google Gemini 2.0 Flash:** Toma las glosas detectadas y las convierte en oraciones naturales y fluidas, corrigiendo gramática y añadiendo contexto.
    *   **Microsoft Edge-TTS:** Sintetiza la oración final en voz de alta fidelidad.

## 📁 Estructura del Proyecto

*   `main_ia_avanzada.py`: Orquestador principal (UI + Cámara + Inferencia).
*   `src/generar_dataset_secuencial.py`: Pipeline para convertir imágenes en secuencias `.npy`.
*   `src/entrenar_secuencial.py`: Script de entrenamiento para el Transformer.
*   `src/modelo_secuencial.py`: Definición de la arquitectura del modelo.
*   `src/vision/holistic.py`: Extractor de landmarks MediaPipe.
*   `config.py`: Configuración centralizada del sistema.

## 🛠️ Guía de Uso Rápido

### 1. Preparación del Dataset
Asegúrate de que las imágenes estén en `datasets/LSC70`. Luego ejecuta:
```bash
python -m src.generar_dataset_secuencial
```

### 2. Entrenamiento del Modelo
Entrena el Transformer con las secuencias generadas:
```bash
python -m src.entrenar_secuencial --epochs 100
```

### 3. Ejecución en Tiempo Real
Inicia el sistema avanzado:
```bash
python main_ia_avanzada.py
```

## 📋 Requisitos y Configuración
*   **Python 3.10+**
*   **API Key:** Crea un archivo `.env` basado en `.env.example` y añade tu `GEMINI_API_KEY`.
*   **Hardware:** Se recomienda GPU (CUDA) para un rendimiento fluido de 30 FPS.

---
*Desarrollado para el reconocimiento de alto impacto del Lenguaje de Señas Colombiano.*
