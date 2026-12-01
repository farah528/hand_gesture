import time, joblib
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

df = pd.read_csv("data/landmarks.csv", dtype={"subject": str})
feat_cols = [c for c in df.columns if c.startswith("f")]

subjects_train = set(df[df.split == "train"].subject)
subjects_test  = set(df[df.split == "test"].subject)

if "none" not in subjects_train and not (subjects_train & subjects_test):
    # Cas A : le split fourni est déjà par sujet
    train, test = df[df.split == "train"], df[df.split == "test"]
    print("Split fourni par Kaggle (par sujet) utilisé.")
else:
    # Cas B : pas d'info de sujet fiable
    train, test = df[df.split == "train"], df[df.split == "test"]
    print("ATTENTION : split non garanti par sujet, risque de fuite de données.")

X_train, y_train = train[feat_cols].values, train.label.values
X_test,  y_test  = test[feat_cols].values,  test.label.values

# Augmentation : miroir (main gauche/droite) sur le train uniquement
X_mirror = X_train.copy().reshape(-1, 21, 3)
X_mirror[:, :, 0] *= -1
X_train = np.vstack([X_train, X_mirror.reshape(-1, 63)])
y_train = np.concatenate([y_train, y_train])

models = {
    "SVM": GridSearchCV(
        make_pipeline(StandardScaler(), SVC(probability=True)),
        {"svc__C": [1, 10, 100], "svc__gamma": ["scale", 0.01], "svc__kernel": ["rbf"]},
        cv=3, n_jobs=-1),
    "RandomForest": GridSearchCV(
        RandomForestClassifier(random_state=42),
        {"n_estimators": [100, 200], "max_depth": [None, 20]},
        cv=3, n_jobs=-1),
}

best_name, best_acc, best_model = None, 0, None
for name, gs in models.items():
    t0 = time.time(); gs.fit(X_train, y_train); t_train = time.time() - t0
    model = gs.best_estimator_

    t0 = time.time(); y_pred = model.predict(X_test)
    t_inf = (time.time() - t0) / len(X_test) * 1000          # ms / échantillon

    acc = accuracy_score(y_test, y_pred)
    print(f"\n=== {name} === acc={acc:.4f} | train={t_train:.1f}s | inférence={t_inf:.3f} ms")
    print("Meilleurs paramètres :", gs.best_params_)
    print(classification_report(y_test, y_pred))

    cm = confusion_matrix(y_test, y_pred, labels=sorted(set(y_test)))
    plt.figure(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=sorted(set(y_test)), yticklabels=sorted(set(y_test)))
    plt.title(f"Matrice de confusion - {name}")
    plt.ylabel("Réel"); plt.xlabel("Prédit"); plt.tight_layout()
    plt.savefig(f"results/cm_{name}.png", dpi=150); plt.close()

    if acc > best_acc:
        best_name, best_acc, best_model = name, acc, model

joblib.dump(best_model, "models/gesture_model.joblib")
print(f"\nMeilleur modèle : {best_name} ({best_acc:.4f}) sauvegardé.")