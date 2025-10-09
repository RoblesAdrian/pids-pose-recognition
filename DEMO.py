import cv2
import mediapipe as mp
import numpy as np
import joblib

# --- 1. Cargar modelo y LabelEncoder ---
model = joblib.load("pose_model_all_landmarks.joblib")
le = joblib.load("label_encoder.joblib")

# --- 2. Inicializar MediaPipe Pose ---
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

# --- 3. Función de normalización ---
def normalize_landmarks(landmarks):
    """
    Normaliza los 33 landmarks:
    - Centra en el punto medio de las caderas (23 y 24)
    - Escala por la distancia entre hombros (11 y 12)
    """
    landmarks = np.array(landmarks)
    hip_center = (landmarks[23] + landmarks[24]) / 2
    landmarks -= hip_center

    shoulder_dist = np.linalg.norm(landmarks[11] - landmarks[12])
    if shoulder_dist == 0:
        shoulder_dist = 1e-6
    landmarks /= shoulder_dist

    return landmarks

# --- 4. Captura de video ---
cap = cv2.VideoCapture(0)

with mp_pose.Pose(static_image_mode=False, model_complexity=2,
                  enable_segmentation=False, min_detection_confidence=0.5) as pose:

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Convertir a RGB
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(image_rgb)

        if results.pose_landmarks:
            h, w, _ = frame.shape
            landmarks = []

            # Extraer coordenadas (x, y) en pixeles
            for lm in results.pose_landmarks.landmark:
                landmarks.append([lm.x * w, lm.y * h])
            landmarks = np.array(landmarks)

            # Normalizar
            normalized = normalize_landmarks(landmarks)

            # Flatten: 33 landmarks × 2 = 66 features
            features = normalized.flatten().reshape(1, -1)

            # Predecir
            pred_class = model.predict(features)[0]
            pred_label = le.inverse_transform([pred_class])[0]

            # Probabilidad opcional
            probs = model.predict_proba(features)[0]
            confidence = np.max(probs)

            # --- Mostrar resultado ---
            cv2.putText(frame, f"Pose: {pred_label}", (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
            cv2.putText(frame, f"Conf: {confidence:.2f}", (10, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

            # Dibujar esqueleto
            mp_drawing.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

            # Dibujar índices de cada landmark
            for idx, (x, y) in enumerate(landmarks):
                cv2.putText(frame, str(idx), (int(x), int(y)),
                            cv2.FONT_HERSHEY_PLAIN, 1, (255, 0, 0), 1)

        # Mostrar ventana
        cv2.imshow("Pose Detection", frame)

        # Salir con 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
