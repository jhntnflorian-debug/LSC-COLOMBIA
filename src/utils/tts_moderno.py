"""
Módulo moderno de Texto a Voz (TTS) que utiliza Microsoft Edge-TTS
para obtener voces ultra realistas, con Pygame para reproducción fluida sin bloqueos.
"""

import asyncio
import os
import tempfile
import threading
import queue

try:
    import edge_tts
    import pygame
    _HAS_EDGE = True
except ImportError:
    _HAS_EDGE = False

class TTSModerno:
    def __init__(self, voz="es-CO-GonzaloNeural", rate="+0%"):
        """
        Voces sugeridas para Colombia: 'es-CO-GonzaloNeural' (Masculino), 'es-CO-SalomeNeural' (Femenino)
        """
        self.voz = voz
        self.rate = rate
        self.queue = queue.Queue()
        
        if _HAS_EDGE:
            pygame.mixer.init()
            # Iniciar hilo de reproducción continuo
            self._thread = threading.Thread(target=self._worker, daemon=True)
            self._thread.start()
        else:
            print("  [TTS Moderno] Faltan dependencias (edge-tts o pygame). Usa el TTS estándar.")

    def _worker(self):
        # El hilo se encarga de sacar textos de la cola y procesarlos uno por uno.
        while True:
            texto = self.queue.get()
            if texto is None:
                break
                
            try:
                # Generar archivo de audio temporal
                temp_file = tempfile.NamedTemporaryFile(suffix=".mp3", delete=False)
                temp_file.close() # Cerramos para que edge-tts pueda escribir
                
                # Ejecutar edge-tts asíncrono sincrónicamente en este hilo
                asyncio.run(self._generate_audio(texto, temp_file.name))
                
                # Reproducir usando Pygame
                pygame.mixer.music.load(temp_file.name)
                pygame.mixer.music.play()
                
                while pygame.mixer.music.get_busy():
                    pygame.time.Clock().tick(10)
                
                # Pequeña pausa y limpieza
                pygame.mixer.music.unload()
                try:
                    os.remove(temp_file.name)
                except OSError:
                    pass
            except Exception as e:
                print(f"  [TTS Error]: {e}")
            finally:
                self.queue.task_done()

    async def _generate_audio(self, texto: str, archivo: str):
        communicate = edge_tts.Communicate(texto, self.voz, rate=self.rate)
        await communicate.save(archivo)

    def hablar_async(self, texto: str):
        """Pone un texto en la cola para ser hablado con la voz realista."""
        if not _HAS_EDGE:
            print(f"  [TTS Fallback (Imprimir)] {texto}")
            return
        self.queue.put(texto)

tts_motor = TTSModerno()
