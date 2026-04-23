"""
Módulo para construir frases naturales a partir de una secuencia de glosas de Lengua de Señas,
utilizando la API oficial de Google GenAI (Gemini).
"""

import os
import asyncio
from typing import List

try:
    from google import genai
    from google.genai import types
    _HAS_GENAI = True
except ImportError:
    _HAS_GENAI = False

class LLMFrases:
    def __init__(self):
        self.api_key = os.environ.get("GEMINI_API_KEY")
        self.client = genai.Client(api_key=self.api_key) if _HAS_GENAI and self.api_key else None
        
        self.system_instruction = (
            "Eres un intérprete experto de Lengua de Señas Colombiana (LSC). "
            "Tu tarea es recibir una lista de palabras (glosas) sueltas detectadas por un modelo "
            "de visión artificial y unirlas para formar una oración coherente, gramaticalmente correcta y "
            "natural en español. Añade preposiciones, conjunciones y conjuga verbos según corresponda. "
            "Solo responde con la oración final. Nada más. Sin comillas ni explicaciones."
        )

    async def construir_frase_async(self, palabras: List[str]) -> str:
        """
        Toma una lista como ['yo', 'querer', 'comer'] y retorna 'Yo quiero comer.'
        """
        if not palabras:
            return ""
            
        texto_crudo = " ".join(palabras)
        
        if not self.client:
            # Fallback simple si no hay API key o librería
            return texto_crudo.capitalize() + "."
            
        prompt = f"Glosas detectadas: {texto_crudo}"
        
        try:
            # Ejecutamos la llamada a la API en un hilo separado para no bloquear el bucle de eventos
            loop = asyncio.get_event_loop()
            response = await loop.run_in_executor(
                None, 
                lambda: self.client.models.generate_content(
                    model='gemini-2.5-pro',
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=self.system_instruction,
                        temperature=0.2, # Baja temperatura para que no invente demasiado
                    ),
                )
            )
            return response.text.strip()
        except Exception as e:
            print(f"  [LLM Error] {e}")
            return texto_crudo.capitalize() + "."

# Instancia global opcional
constructor_frases = LLMFrases()
