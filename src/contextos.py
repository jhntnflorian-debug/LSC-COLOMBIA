"""
Contextos de senas soportados y sus traducciones a voz.
Actualizado con todas las clases detectadas en el dataset LSC70.
"""

import os
from config import MODELOS_DIR, RESULTADOS_DIR

CONTEXTO_DEFAULT = "saludos"

# Todas las clases detectadas en el dataset físico
LSC70_CLASSES = [
    "1", "4", "5", "6", "7", "8", "9", "10", 
    "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", 
    "N", "NN", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z",
    "ANNOS", "BUENAS", "DIAS", "GUSTAR", "HOLA", "LICOR", "MIL", "MILLON", 
    "NOCHES", "NOMBRE", "TARDES", "YO"
]

CONTEXTOS = {
    "saludos": ["HOLA", "BUENAS", "TARDES", "NOCHES", "NOMBRE"],
    "lsc70_full": LSC70_CLASSES
}

TRADUCCIONES_TTS = {
    "HOLA":   "Hola",
    "BUENAS": "Buenas",
    "TARDES": "Buenas tardes",
    "NOCHES": "Buenas noches",
    "NOMBRE": "Mi nombre es",
    "ANNOS":  "años",
    "YO":     "Yo",
    "DIAS":   "Días"
}

def listar_contextos() -> list:
    return list(CONTEXTOS.keys())

def clases_de(contexto: str) -> list:
    if contexto not in CONTEXTOS:
        return LSC70_CLASSES
    return CONTEXTOS[contexto]

def rutas_de(contexto: str) -> dict:
    return {
        "modelo":   os.path.join(MODELOS_DIR,    f"mejor_modelo_{contexto}.pth"),
        "clases":   os.path.join(MODELOS_DIR,    f"clases_{contexto}.json"),
        "curvas":   os.path.join(RESULTADOS_DIR, f"curvas_{contexto}.png"),
        "reporte":  os.path.join(RESULTADOS_DIR, f"reporte_{contexto}.txt"),
        "matriz":   os.path.join(RESULTADOS_DIR, f"matriz_confusion_{contexto}.png"),
    }

def texto_para_voz(clase: str) -> str:
    return TRADUCCIONES_TTS.get(clase, clase.lower())
