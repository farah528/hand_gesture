import os, re, cv2, pandas as pd
import mediapipe as mp
from tqdm import tqdm
from utils import preprocess, landmarks_to_features

DATASET = "data"                       # contient train/ et test/
OUT_CSV = "data/landmarks.csv"
KNOWN = {"palm", "l", "fist", "fist_moved", "thumb", "index",
         "ok", "palm_moved", "c", "down"}
LABEL_MAP = {"fist_moved": "fist", "palm_moved": "palm"}
EXT = (".png", ".jpg", ".jpeg")

def parse_path(path):
    """Retourne (split, subject, label) à partir du chemin."""
    parts = os.path.normpath(path).split(os.sep)
    split = next((p for p in parts if p in ("train", "test")), "unknown")
    subject = next((p for p in parts if re.fullmatch(r"\d{2}", p)), "none")
    label = None
    for p in parts:
        name = re.sub(r"^\d+_", "", p)          # "03_fist" -> "fist"
        if name in KNOWN:
            label = LABEL_MAP.get(name, name)
    return split, subject, label

# 1) lister toutes les images
files = []
for root, _, fnames in os.walk(DATASET):
    for f in fnames:
        if f.lower().endswith(EXT):
            files.append(os.path.join(root, f))
print(f"{len(files)} images trouvées")

# 2) extraction
rows, stats = [], {}
mp_hands = mp.solutions.hands
with mp_hands.Hands(static_image_mode=True, max_num_hands=1,
                    min_detection_confidence=0.3) as hands:
    for path in tqdm(files):
        split, subject, label = parse_path(os.path.dirname(path))
        if label is None:
            continue
        img = cv2.imread(path)
        if img is None:
            continue
        img = preprocess(img)
        res = hands.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        stats.setdefault(label, [0, 0])
        stats[label][1] += 1
        if res.multi_hand_landmarks:
            feats = landmarks_to_features(res.multi_hand_landmarks[0],
                                          img.shape[1], img.shape[0])
            rows.append([split, subject, label, *feats])
            stats[label][0] += 1

cols = ["split", "subject", "label"] + [f"f{i}" for i in range(63)]
df = pd.DataFrame(rows, columns=cols)
df.to_csv(OUT_CSV, index=False)

print("\nTaux de détection par geste :")
for k, (ok, total) in stats.items():
    print(f"{k:10s} {ok}/{total} = {100*ok/total:.1f}%")
print("\nSujets par split :")
print(df.groupby("split").subject.unique())