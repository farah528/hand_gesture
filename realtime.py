import time, collections
import cv2, joblib, numpy as np
import mediapipe as mp
from utils import landmarks_to_features

model = joblib.load("models/gesture_model.joblib")
mp_hands, mp_draw = mp.solutions.hands, mp.solutions.drawing_utils
history = collections.deque(maxlen=7)       # lissage par vote majoritaire

cap = cv2.VideoCapture(0)
prev = time.time()

with mp_hands.Hands(static_image_mode=False, max_num_hands=1,
                    min_detection_confidence=0.6, min_tracking_confidence=0.5) as hands:
    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)                       # effet miroir
        h, w = frame.shape[:2]
        res = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        text = "Aucune main"
        if res.multi_hand_landmarks:
            lm = res.multi_hand_landmarks[0]
            mp_draw.draw_landmarks(frame, lm, mp_hands.HAND_CONNECTIONS)
            feats = landmarks_to_features(lm, w, h).reshape(1, -1)
            proba = model.predict_proba(feats)[0]
            pred = model.classes_[proba.argmax()]
            history.append(pred)
            smooth = max(set(history), key=history.count)
            text = f"{smooth} ({proba.max()*100:.0f}%)"
        else:
            history.clear()

        now = time.time(); fps = 1 / (now - prev); prev = now
        cv2.putText(frame, text, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 0), 3)
        cv2.putText(frame, f"FPS: {fps:.0f}", (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)
        cv2.imshow("Hand Gesture Recognition", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release(); cv2.destroyAllWindows()