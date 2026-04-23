import cv2
import numpy as np
import mediapipe as mp
from src.utils.clahe import preprocesar_para_lsc

# Importación robusta para diferentes versiones de MediaPipe
try:
    import mediapipe.python.solutions.holistic as mp_holistic
except ImportError:
    try:
        mp_holistic = mp.solutions.holistic
    except AttributeError:
        from mediapipe.python.solutions import holistic as mp_holistic

class HolisticExtractor:
    """
    Extractor de landmarks consistente (siempre 1662 puntos).
    Incluye pre-procesamiento adaptativo para iluminacion y ruido.
    """
    def __init__(self, min_detection_confidence=0.5, min_tracking_confidence=0.5, model_complexity=1):
        self.model = mp_holistic.Holistic(
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
            model_complexity=model_complexity,
            refine_face_landmarks=False
        )
    
    def process_frame(self, frame, adaptativo=True):
        """
        Procesa un frame BGR.
        Si adaptativo=True, aplica normalizacion de luz y reducción de ruido.
        """
        if adaptativo:
            frame = preprocesar_para_lsc(frame)
            
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image_rgb.flags.writeable = False
        results = self.model.process(image_rgb)
        image_rgb.flags.writeable = True
        return results, self._extract_keypoints(results)
    
    def _extract_keypoints(self, results):
        # Extraer landmarks base
        pose_res = results.pose_landmarks.landmark if results.pose_landmarks else None
        face_res = results.face_landmarks.landmark if results.face_landmarks else None
        lh_res = results.left_hand_landmarks.landmark if results.left_hand_landmarks else None
        rh_res = results.right_hand_landmarks.landmark if results.right_hand_landmarks else None

        # --- Lógica de Normalización Pro ---
        # Usamos los hombros (11, 12) como referencia de centro y escala
        center_x, center_y, center_z = 0.5, 0.5, 0.0
        scale = 1.0
        
        if pose_res:
            # Centro del pecho = punto medio entre hombros
            center_x = (pose_res[11].x + pose_res[12].x) / 2
            center_y = (pose_res[11].y + pose_res[12].y) / 2
            center_z = (pose_res[11].z + pose_res[12].z) / 2
            
            # Escala = distancia euclidiana entre hombros
            scale = np.sqrt(
                (pose_res[11].x - pose_res[12].x)**2 + 
                (pose_res[11].y - pose_res[12].y)**2 + 
                (pose_res[11].z - pose_res[12].z)**2
            )
            if scale < 1e-6: scale = 1.0 # Evitar división por cero

        def norm_pt(pt, is_pose=False):
            # Restar centro y dividir por escala
            nx = (pt.x - center_x) / scale
            ny = (pt.y - center_y) / scale
            nz = (pt.z - center_z) / scale
            if is_pose:
                return [nx, ny, nz, pt.visibility]
            return [nx, ny, nz]

        # Pose (33, 4) -> 132
        pose = np.array([norm_pt(res, True) for res in pose_res]).flatten() if pose_res else np.zeros(33*4)
        
        # Face (468, 3) -> 1404
        if face_res:
            face = np.array([norm_pt(res) for res in face_res[:468]]).flatten()
        else:
            face = np.zeros(468*3)
            
        # Left Hand (21, 3) -> 63
        lh = np.array([norm_pt(res) for res in lh_res]).flatten() if lh_res else np.zeros(21*3)
            
        # Right Hand (21, 3) -> 63
        rh = np.array([norm_pt(res) for res in rh_res]).flatten() if rh_res else np.zeros(21*3)
            
        return np.concatenate([pose, face, lh, rh])
        
    def close(self):
        self.model.close()
