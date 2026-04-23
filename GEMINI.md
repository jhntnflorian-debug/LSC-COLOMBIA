# Gemini CLI Context: LSC Recognition System (Versión Pro SOTA)

Este proyecto es un sistema de alto rendimiento para el reconocimiento de Lenguaje de Señas Colombiano (LSC). Integra visión artificial SOTA, arquitecturas de aprendizaje profundo secuenciales (Transformers) y modelos de lenguaje de gran tamaño (LLMs) para proporcionar traducción en tiempo real de señas a lenguaje natural y síntesis de voz de alta fidelidad.

## 🚀 Arquitectura Pro

- **Visión:** MediaPipe Holistic para la extracción de 1,662 puntos clave (pose, rostro, manos).
- **Modelo de Inferencia:** `SignLanguageTransformer` (SOTA) que analiza ventanas temporales de 30 frames para capturar la dinámica de las señas.
- **Inteligencia:** Google Gemini 2.0 Flash para la transformación de glosas en español natural y fluido.
- **Salida:** Microsoft Edge-TTS para voz neuronal de alta calidad.
- **UI:** Renderizado avanzado con PIL para una interfaz fluida con transparencias y anti-aliasing.

## 📁 Estructura del Proyecto

- `main_ia_avanzada.py`: Orquestador principal del sistema Pro.
- `src/generar_dataset_secuencial.py`: Convierte el dataset de imágenes en secuencias de landmarks para el Transformer.
- `src/entrenar_secuencial.py`: Pipeline de entrenamiento para el modelo Transformer.
- `src/modelo_secuencial.py`: Arquitectura del Transformer.
- `src/vision/holistic.py`: Extractor de landmarks integrado.
- `DOCUMENTACION_LSC.md`: Guía unificada de usuario y desarrollador.

## 🛠️ Comandos Clave

- **Generar Datos:** `python -m src.generar_dataset_secuencial`.
- **Entrenar:** `python -m src.entrenar_secuencial --epochs 100`.
- **Ejecutar:** `python main_ia_avanzada.py`.

## 🧪 Validación y Desarrollo

1. **Datos:** El sistema busca imágenes en `datasets/LSC70` y genera secuencias en `datasets/LSC70_SEQUENTIAL`.
2. **API:** Requiere `GEMINI_API_KEY` en el archivo `.env`.
3. **Flujo:** La inferencia es asíncrona (threading/asyncio), lo que garantiza que la interfaz de cámara no se congele durante las llamadas al LLM o TTS.
4. **Limpieza:** Se han purgado los scripts de la Fase 1 (CNN estática) para centrar el desarrollo en la tecnología de secuencias SOTA.
