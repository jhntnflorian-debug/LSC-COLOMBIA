import cv2
import mediapipe as mp

# Utilidades de dibujo de MediaPipe
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles
mp_holistic = mp.solutions.holistic

def draw_styled_landmarks(image, results):
    """
    Dibuja los puntos clave detectados por Holistic en la imagen,
    con estilos y colores personalizados para mejorar la visualización.
    """
    # Estilo minimalista: Blanco y fino
    SPEC_POINTS = mp_drawing.DrawingSpec(color=(255, 255, 255), thickness=1, circle_radius=1)
    SPEC_LINES = mp_drawing.DrawingSpec(color=(220, 220, 220), thickness=1, circle_radius=1)

    # 1. Dibujar conexiones de la cara (Malla facial / Face Mesh)
    if results.face_landmarks:
        mp_drawing.draw_landmarks(
            image, 
            results.face_landmarks, 
            mp_holistic.FACEMESH_TESSELATION, 
            SPEC_POINTS,
            SPEC_LINES
        )
        
    # 2. Dibujar conexiones de la pose (Cuerpo/Brazos)
    if results.pose_landmarks:
        mp_drawing.draw_landmarks(
            image, 
            results.pose_landmarks, 
            mp_holistic.POSE_CONNECTIONS,
            SPEC_POINTS,
            SPEC_LINES
        )
        
    # 3. Dibujar conexiones de la Mano Izquierda
    if results.left_hand_landmarks:
        mp_drawing.draw_landmarks(
            image, 
            results.left_hand_landmarks, 
            mp_holistic.HAND_CONNECTIONS, 
            SPEC_POINTS,
            SPEC_LINES
        )

    # 4. Dibujar conexiones de la Mano Derecha
    if results.right_hand_landmarks:
        mp_drawing.draw_landmarks(
            image, 
            results.right_hand_landmarks, 
            mp_holistic.HAND_CONNECTIONS, 
            SPEC_POINTS,
            SPEC_LINES
        )
