"""
Utilidades para renderizar interfaces de usuario elegantes, modernas y bonitas 
directamente sobre los frames de OpenCV utilizando PIL (Python Imaging Library).
Permite transparencias, bordes redondeados y fuentes TrueType (ej. Arial, Roboto) con Anti-Aliasing.
"""

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

def renderizar_texto_bonito(frame, texto, posicion, font_size=32, 
                            color_texto=(255, 255, 255), color_fondo=(0, 0, 0), 
                            alfa_fondo=180, borde_radio=10):
    """
    Dibuja un texto hermoso con antialiasing y un fondo semi-transparente redondeado.
    
    Args:
        frame: Imagen NumPy BGR de OpenCV.
        texto: Texto a renderizar.
        posicion: (x, y) esquina superior izquierda del área donde se dibujará.
        font_size: Tamaño de la fuente (puntos).
        color_texto: RGB tupla para el texto.
        color_fondo: RGB tupla para la caja de fondo.
        alfa_fondo: Opacidad del fondo (0-255).
        borde_radio: Radio de redondeo de las esquinas del fondo.
    """
    # Convertir frame de OpenCV (BGR) a formato PIL (RGBA)
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(frame_rgb).convert("RGBA")
    
    # Crear una capa transparente del mismo tamaño que la imagen
    overlay = Image.new("RGBA", pil_img.size, (255, 255, 255, 0))
    draw = ImageDraw.Draw(overlay)
    
    # Intentar cargar una fuente bonita; si falla, usa la por defecto
    try:
        # En Windows: Arial. En Linux: DejaVuSans. En Mac: Helvetica.
        import os
        if os.name == 'nt':
            font = ImageFont.truetype("arialbd.ttf", font_size)
        else:
            font = ImageFont.truetype("DejaVuSans-Bold.ttf", font_size)
    except IOError:
        font = ImageFont.load_default()

    # Calcular el tamaño del texto para el rectángulo de fondo
    # (Usar textbbox en versiones modernas de Pillow)
    if hasattr(font, 'getbbox'):
        left, top, right, bottom = font.getbbox(texto)
        text_w = right - left
        text_h = bottom - top
    else:
        # Fallback para versiones muy antiguas
        text_w, text_h = draw.textsize(texto, font=font)
    
    # Agregar padding (margen interno)
    padding_x = int(font_size * 0.6)
    padding_y = int(font_size * 0.4)
    
    x, y = posicion
    
    # Definir la caja de fondo (Left, Top, Right, Bottom)
    box = [x, y, x + text_w + padding_x * 2, y + text_h + padding_y * 2]
    
    # Dibujar rectángulo redondeado semi-transparente
    color_fondo_rgba = (*color_fondo, alfa_fondo)
    draw.rounded_rectangle(box, radius=borde_radio, fill=color_fondo_rgba)
    
    # Dibujar el texto (en PIL el formato es RGB)
    draw.text((x + padding_x, y + padding_y - (text_h * 0.1)), texto, font=font, fill=(*color_texto, 255))
    
    # Componer (Alpha composite)
    out_img = Image.alpha_composite(pil_img, overlay)
    
    # Devolver a formato BGR para OpenCV
    return cv2.cvtColor(np.array(out_img), cv2.COLOR_RGBA2BGR)

def cvt_rgba_to_bgr(np_img):
    """Helper si la versión de OpenCV difiere"""
    return cv2.cvtColor(np_img, cv2.COLOR_RGBA2BGR)
