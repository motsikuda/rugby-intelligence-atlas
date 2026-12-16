import os, joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

MODEL_PATH = "models/set_piece_classifier.joblib"
LABELS = ["OPEN_PHASE_ATTACK","SCRUM_PLATFORM","LINEOUT_CONTEST","DRIVING_MAUL","TERRITORIAL_KICK_CHASE","RED_ZONE_GOAL_LINE_STAND"]

def train_and_save_classifier():
    rng = np.random.default_rng(42)
    X, y = [], []
    for _ in range(250):
        X.append([rng.uniform(10,110), rng.uniform(0.6,5.0), 0, rng.integers(1,4), rng.uniform(5.0,16.0), rng.uniform(8.0,24.0), rng.uniform(1.0,1.25), rng.uniform(2.6,6.5), 0]); y.append(0)
        X.append([rng.uniform(10,110), rng.uniform(0.6,5.0), 0, rng.integers(4,10), rng.uniform(1.5,5.2), rng.uniform(2.0,6.5), rng.uniform(0.8,1.2), rng.uniform(0.2,1.9), 0]); y.append(1)
        X.append([rng.uniform(40,115), rng.uniform(0.5,3.5), rng.integers(0,2), rng.integers(3,9), rng.uniform(1.5,5.5), rng.uniform(4.5,16.0), rng.uniform(1.12,1.60), rng.uniform(0.3,2.5), rng.integers(0,2)]); y.append(2)
        X.append([rng.uniform(35,115), rng.uniform(0.5,3.5), 0, rng.integers(4,11), rng.uniform(1.8,5.5), rng.uniform(2.5,7.0), rng.uniform(0.85,1.25), rng.uniform(0.8,2.8), 0]); y.append(3)
        X.append([rng.uniform(10,110), rng.uniform(0.6,5.0), 0, rng.integers(1,4), rng.uniform(8.0,22.0), rng.uniform(8.0,24.0), rng.uniform(1.0,1.3), rng.uniform(4.5,8.5), 0]); y.append(4)
        X.append([rng.uniform(50,115), rng.uniform(0.5,3.0), 0, rng.integers(3,9), rng.uniform(2.0,6.0), rng.uniform(7.0,20.0), rng.uniform(0.85,1.2), rng.uniform(0.4,3.0), 0]); y.append(5)
    X_tr, X_te, y_tr, y_te = train_test_split(np.array(X), np.array(y), test_size=0.2, random_state=42)
    clf = RandomForestClassifier(n_estimators=160, random_state=42).fit(X_tr, y_tr)
    acc = round(float(clf.score(X_te, y_te))*100, 1)
    os.makedirs("models", exist_ok=True)
    joblib.dump(clf, MODEL_PATH)
    return clf, acc

def predict_set_piece_ml(feats: list) -> tuple:
    clf = joblib.load(MODEL_PATH) if os.path.exists(MODEL_PATH) else train_and_save_classifier()[0]
    probs = clf.predict_proba([feats])[0]
    idx = int(np.argmax(probs))
    return LABELS[idx], round(float(probs[idx]), 3)
