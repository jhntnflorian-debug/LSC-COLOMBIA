"""
Sistema de Inteligencia Artificial Avanzado para LSC (Version SOTA).

Integra:
1. Transformer sobre secuencias de landmarks (MediaPipe Holistic 1662d).
2. Google Gemini LLM para convertir glosas en lenguaje natural.
3. Microsoft Edge-TTS para sintesis de voz neuronal.
4. Renderizado UI con PIL.
"""

import argparse
import json
import os
import time
import asyncio
import threading
from collections import deque

import cv2
import torch
import numpy as np

from config import (
    DEVICE, CAMERA_INDEX, MIN_DETECTION_CONFIDENCE, MIN_TRACKING_CONFIDENCE,
    HOLISTIC_MODEL_COMPLEXITY, ADAPTIVE_PREPROCESS,
    SEQUENCE_LENGTH, UMBRAL_CORTE, STABILIZER_WINDOW, STABILIZER_THRESHOLD,
)
from src.contextos import CONTEXTO_DEFAULT, rutas_de
from src.modelo_secuencial import crear_modelo_secuencial
from src.vision.holistic import HolisticExtractor
from src.vision.visualization import draw_styled_landmarks
from src.utils.clahe import preprocesar_para_lsc

from src.utils.llm_frases import constructor_frases
from src.utils.tts_moderno import tts_motor
from src.utils.ui_moderna import renderizar_texto_bonito


class PhraseBufferAvanzado:
    """Acumula glosas y dispara la formacion de frases por el LLM."""
    def __init__(self, gap_seconds=4.0):
        self.gap_seconds = gap_seconds
        self._signs = []
        self._last_time = 0.0
        self._last_added_sign = None # Memoria global para evitar repeticiones molestas

    def add(self, sign_name):
        # Evita repetir la misma palabra consecutivamente en la misma sesion de buffer
        if self._signs and self._signs[-1] == sign_name:
            return False
            
        # Evita re-disparar la misma palabra inmediatamente despues de un flush 
        # a menos que haya pasado un tiempo de gracia
        if sign_name == self._last_added_sign and (time.time() - self._last_time) < 5.0:
            return False

        self._signs.append(sign_name)
        self._last_added_sign = sign_name
        self._last_time = time.time()
        return True

    def should_flush(self):
        return bool(self._signs) and (time.time() - self._last_time) >= self.gap_seconds

    def flush(self):
        phrase = list(self._signs)
        self._signs = []
        # No reseteamos _last_added_sign aqui para mantener la memoria entre frases cortas
        return phrase


class SignStabilizer:
    """Estabiliza predicciones para evitar parpadeos."""
    def __init__(self, window_size=5, threshold=0.6):
        self.window_size = window_size
        self.threshold = threshold
        self.history = deque(maxlen=window_size)

    def update(self, sign_idx):
        self.history.append(sign_idx)
        if len(self.history) < self.window_size:
            return None

        counts = {}
        for idx in self.history:
            if idx is not None:
                counts[idx] = counts.get(idx, 0) + 1
        if not counts:
            return None

        most_common = max(counts, key=counts.get)
        reliability = counts[most_common] / self.window_size
        return most_common if reliability >= self.threshold else None

    def reset(self):
        self.history.clear()


class AsyncLLMProcessor:
    """Procesamiento asincrono de LLM y TTS."""
    def __init__(self, loop):
        self.loop = loop
        self.frase_generada = ""
        self.en_progreso = False

    def procesar(self, glosas):
        if self.en_progreso or not glosas:
            return
        thread = threading.Thread(target=self._run_async, args=(glosas,), daemon=True)
        thread.start()

    def _run_async(self, glosas):
        self.en_progreso = True
        try:
            future = asyncio.run_coroutine_threadsafe(
                constructor_frases.construir_frase_async(glosas), self.loop
            )
            oracion = future.result(timeout=10)
            self.frase_generada = oracion
            tts_motor.hablar_async(oracion)
        except Exception as e:
            print(f"[ERROR LLM] {e}")
            fallback = " ".join(glosas).capitalize() + "."
            self.frase_generada = fallback
            tts_motor.hablar_async(fallback)
        finally:
            self.en_progreso = False


def cargar_modelo_pro(contexto):
    r = rutas_de(contexto)
    if not os.path.exists(r["clases"]):
        print(f"[ERROR] No se encontraron las clases en {r['clases']}")
        return None, None

    with open(r["clases"], "r", encoding="utf-8") as f:
        clases_dict = json.load(f)
    clases = sorted(clases_dict.keys(), key=lambda x: clases_dict[x])

    seq_model_path = r["modelo"].replace(".pth", "_seq.pth")
    if not os.path.exists(seq_model_path):
        print(f"[ERROR] No se encontro el modelo SOTA en {seq_model_path}")
        print("Entrena con: python -m src.entrenar_secuencial")
        return None, clases

    # Auto-detectar d_model del checkpoint para evitar size mismatch
    state_dict = torch.load(seq_model_path, map_location=DEVICE, weights_only=True)
    d_model = state_dict["cls_token"].shape[-1]  # [1, 1, d_model]
    print(f"[INFO] Checkpoint detectado con d_model={d_model}")
    model = crear_modelo_secuencial(len(clases), DEVICE, d_model=d_model)
    model.load_state_dict(state_dict)
    model.eval()
    print(f"[INFO] Transformer cargado ({len(clases)} clases, seq_len={SEQUENCE_LENGTH}).")
    return model, clases


def main(contexto=CONTEXTO_DEFAULT, camera_index=CAMERA_INDEX, seq_len=SEQUENCE_LENGTH,
         umbral=UMBRAL_CORTE, debug=False, flip_display=True):
    model, clases = cargar_modelo_pro(contexto)
    if not model:
        return

    extractor = HolisticExtractor(
        min_detection_confidence=MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
        model_complexity=HOLISTIC_MODEL_COMPLEXITY
    )
    stabilizer = SignStabilizer(window_size=STABILIZER_WINDOW, threshold=STABILIZER_THRESHOLD)
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print(f"[ERROR] No se pudo abrir la camara {camera_index}")
        return

    phrase_buf = PhraseBufferAvanzado()
    secuencia_buffer = deque(maxlen=seq_len)
    cooldown_frames = 0  # bloquea nuevas detecciones un rato despues de disparar

    loop = asyncio.new_event_loop()
    threading.Thread(
        target=lambda l: (asyncio.set_event_loop(l), l.run_forever()),
        args=(loop,), daemon=True,
    ).start()
    llm_proc = AsyncLLMProcessor(loop)

    print("=" * 60)
    print(f" LSC SOTA: TRANSFORMER + GEMINI + TTS   umbral={umbral:.2f}  seq={seq_len}")
    print(f" AMBIENTE: adaptativo={ADAPTIVE_PREPROCESS}  complejidad={HOLISTIC_MODEL_COMPLEXITY}")
    print("=" * 60)
    print(" q=salir  c=limpiar  d=toggle debug")

    frame_idx = 0

    try:
        while True:
            ret, frame_raw = cap.read()
            if not ret:
                break
            h, w = frame_raw.shape[:2]

            # --- Preprocesamiento Adaptativo ---
            # Si ADAPTIVE_PREPROCESS está activo, mejoramos el frame antes de dárselo a MediaPipe
            frame_input = frame_raw.copy()
            if ADAPTIVE_PREPROCESS:
                frame_input = preprocesar_para_lsc(frame_input)

            # IMPORTANTE: el modelo se entreno con landmarks en coordenadas nativas.
            # Procesamos frame SIN voltear para mantener consistencia LH/RH con training.
            results, keypoints = extractor.process_frame(frame_input, adaptativo=False)
            manos_detectadas = bool(results.left_hand_landmarks or results.right_hand_landmarks)

            if manos_detectadas:
                secuencia_buffer.append(keypoints)
            elif len(secuencia_buffer) > 0:
                secuencia_buffer.popleft()

            prob_max, raw_idx = 0.0, None
            top3 = []
            
            # Movimiento mínimo: calculamos la variación de los landmarks en el buffer
            movimiento_detectado = False
            if len(secuencia_buffer) == seq_len:
                arr_seq = np.array(secuencia_buffer)
                # Calculamos la desviación estándar promedio de los puntos de las manos
                # Los landmarks de las manos están al final del vector (1662 total)
                # Pose(132) + Face(1404) + LH(63) + RH(63)
                manos_seq = arr_seq[:, 132+1404:] 
                std_mov = np.mean(np.std(manos_seq, axis=0))
                # Un umbral de 0.005 suele ser suficiente para detectar movimiento real
                if std_mov > 0.005:
                    movimiento_detectado = True
                
                if movimiento_detectado:
                    seq_tensor = torch.tensor(arr_seq, dtype=torch.float32).unsqueeze(0).to(DEVICE)
                    with torch.no_grad():
                        logits = model(seq_tensor)
                        probs = torch.softmax(logits, dim=1)
                        pm, pred = torch.max(probs, 1)
                        prob_max, raw_idx = pm.item(), int(pred.item())
                        if debug:
                            vals, idxs = torch.topk(probs[0], k=min(3, len(clases)))
                            top3 = [(clases[int(i)], float(v)) for v, i in zip(vals, idxs)]
                elif debug and frame_idx % 30 == 0:
                    print(f"[DBG] Sin movimiento suficiente (std={std_mov:.5f})")

            if cooldown_frames > 0:
                cooldown_frames -= 1
                candidato = None
            else:
                candidato = raw_idx if (prob_max >= umbral and movimiento_detectado) else None

            stable_idx = stabilizer.update(candidato)

            if stable_idx is not None:
                glosa = clases[stable_idx]
                if phrase_buf.add(glosa):
                    print(f"[DETECTADO] {glosa}  (conf={prob_max:.2f})")
                    cooldown_frames = seq_len  # deja pasar seq_len frames antes de volver a decidir
                    stabilizer.reset()
                    secuencia_buffer.clear() # Limpiamos para evitar repetir la misma seña inmediatamente

            if debug and frame_idx % 15 == 0:
                manos_txt = "LH+RH" if (results.left_hand_landmarks and results.right_hand_landmarks) \
                    else "LH" if results.left_hand_landmarks \
                    else "RH" if results.right_hand_landmarks \
                    else "--"
                top3_txt = " ".join(f"{n}:{p:.2f}" for n, p in top3) if top3 else "n/a"
                print(f"[DBG f={frame_idx:04d}] manos={manos_txt} buf={len(secuencia_buffer)}/{seq_len} "
                      f"prob={prob_max:.2f} top3=[{top3_txt}] cd={cooldown_frames}")

            # --- Render UI ---
            # Si debug está ON, mostramos el frame preprocesado para ver qué ve la IA (normalización, etc)
            frame_to_draw = frame_input if debug else frame_raw
            draw_styled_landmarks(frame_to_draw, results)
            frame_show = cv2.flip(frame_to_draw, 1) if flip_display else frame_to_draw

            # Barra de confianza y estado
            color_barra = (0, 255, 0) if prob_max >= umbral else (0, 165, 255)
            if len(secuencia_buffer) < seq_len:
                estado_txt = f"Capturando... ({len(secuencia_buffer)}/{seq_len})"
                color_barra = (100, 100, 100)
            elif not movimiento_detectado:
                estado_txt = "Esperando movimiento..."
                color_barra = (200, 200, 0)
            elif prob_max < umbral:
                estado_txt = f"Baja confianza ({prob_max:.2f})"
            else:
                estado_txt = f"Detectado: {clases[raw_idx] if raw_idx is not None else ''}"

            cv2.rectangle(frame_show, (20, 20), (int(20 + 200 * (prob_max if movimiento_detectado else 0)), 40), color_barra, -1)
            cv2.putText(frame_show, estado_txt, (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

            if debug and top3:
                for i, (n, p) in enumerate(top3):
                    cv2.putText(frame_show, f"{n}: {p:.2f}", (20, 90 + 22 * i),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 255, 200), 1)

            texto_glosas = " ".join(phrase_buf._signs) if phrase_buf._signs else "Realiza una sena..."
            frame_show = renderizar_texto_bonito(frame_show, texto=texto_glosas,
                                                 posicion=(20, h - 140), font_size=28)
            if llm_proc.frase_generada:
                frame_show = renderizar_texto_bonito(
                    frame_show, texto=llm_proc.frase_generada, posicion=(20, h - 80),
                    font_size=40, color_texto=(255, 220, 50), color_fondo=(20, 20, 60),
                )
            if llm_proc.en_progreso:
                cv2.circle(frame_show, (w - 30, 30), 10, (0, 255, 255), -1)

            cv2.imshow("LSC PRO SOTA", frame_show)

            if phrase_buf.should_flush():
                llm_proc.procesar(phrase_buf.flush())

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            if key == ord('c'):
                phrase_buf.flush()
                llm_proc.frase_generada = ""
                secuencia_buffer.clear()
                stabilizer.reset()
                cooldown_frames = 0
            if key == ord('d'):
                debug = not debug
                print(f"[DBG] debug={'ON' if debug else 'OFF'}")

            frame_idx += 1

    finally:
        cap.release()
        cv2.destroyAllWindows()
        extractor.close()
        loop.call_soon_threadsafe(loop.stop)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--contexto", default=CONTEXTO_DEFAULT)
    p.add_argument("--camera", type=int, default=CAMERA_INDEX)
    p.add_argument("--umbral", type=float, default=UMBRAL_CORTE)
    p.add_argument("--debug", action="store_true")
    p.add_argument("--no-flip-display", action="store_true",
                   help="No voltea el video en pantalla (por defecto se voltea para efecto espejo)")
    args = p.parse_args()
    main(
        contexto=args.contexto,
        camera_index=args.camera,
        umbral=args.umbral,
        debug=args.debug,
        flip_display=not args.no_flip_display,
    )
