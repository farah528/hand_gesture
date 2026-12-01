import numpy as np
import cv2

def pad_to_square(img):
    """Ajoute des bandes noires pour obtenir une image carrée (meilleure détection)."""
    h, w = img.shape[:2]
    size = max(h, w)
    top = (size - h) // 2
    left = (size - w) // 2
    return cv2.copyMakeBorder(img, top, size - h - top, left, size - w - left,
                              cv2.BORDER_CONSTANT, value=(0, 0, 0))

def preprocess(img_bgr, size=480, gray=True):
    """Prétraitement : niveaux de gris + CLAHE (contraste) + redimensionnement."""
    if gray:
        g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        g = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(g)
        img_bgr = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)  # MediaPipe veut 3 canaux
    img_bgr = pad_to_square(img_bgr)
    return cv2.resize(img_bgr, (size, size))

def landmarks_to_features(hand_landmarks, w, h):
    """21 points MediaPipe -> vecteur de 63 valeurs normalisées."""
    pts = np.array([[l.x * w, l.y * h, l.z * w] for l in hand_landmarks.landmark])
    pts = pts - pts[0]                                   # 1) origine = poignet
    scale = np.linalg.norm(pts[:, :2], axis=1).max()     # 2) taille de la main
    if scale < 1e-6:
        scale = 1.0
    pts = pts / scale
    return pts.flatten()                                 # 63 valeurs