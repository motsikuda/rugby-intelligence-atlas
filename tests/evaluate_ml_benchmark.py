import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from src.models.spatial_cv.set_piece_ml_classifier import train_and_save_classifier, LABELS
from src.models.spatial_cv.kit_aware_vision import KitAwareVisionEngine

def run_scientific_benchmark():
    clf, acc = train_and_save_classifier()
    rng = np.random.default_rng(99)
    X_ev, y_ev = [], []
    for _ in range(40):
        X_ev.append([rng.uniform(10,110), rng.uniform(0.6,5.0), 0, rng.integers(1,4), rng.uniform(5.0,16.0), rng.uniform(8.0,24.0), rng.uniform(1.0,1.25), rng.uniform(2.6,6.5), 0]); y_ev.append(0)
        X_ev.append([rng.uniform(10,110), rng.uniform(0.6,5.0), 0, rng.integers(4,10), rng.uniform(1.5,5.2), rng.uniform(2.0,6.5), rng.uniform(0.8,1.2), rng.uniform(0.2,1.9), 0]); y_ev.append(1)
        X_ev.append([rng.uniform(40,115), rng.uniform(0.5,3.5), rng.integers(0,2), rng.integers(3,9), rng.uniform(1.5,5.5), rng.uniform(4.5,16.0), rng.uniform(1.12,1.60), rng.uniform(0.3,2.5), rng.integers(0,2)]); y_ev.append(2)
        X_ev.append([rng.uniform(35,115), rng.uniform(0.5,3.5), 0, rng.integers(4,11), rng.uniform(1.8,5.5), rng.uniform(2.5,7.0), rng.uniform(0.85,1.25), rng.uniform(0.8,2.8), 0]); y_ev.append(3)
        X_ev.append([rng.uniform(10,110), rng.uniform(0.6,5.0), 0, rng.integers(1,4), rng.uniform(8.0,22.0), rng.uniform(8.0,24.0), rng.uniform(1.0,1.3), rng.uniform(4.5,8.5), 0]); y_ev.append(4)
        X_ev.append([rng.uniform(50,115), rng.uniform(0.5,3.0), 0, rng.integers(3,9), rng.uniform(2.0,6.0), rng.uniform(7.0,20.0), rng.uniform(0.85,1.2), rng.uniform(0.4,3.0), 0]); y_ev.append(5)
    preds = clf.predict(np.array(X_ev))
    print("=== 1. FORMATION CLASSIFIER SCIENTIFIC REPORT ===")
    print(classification_report(y_ev, preds, target_names=LABELS, digits=3))
    print("Confusion Matrix:\n", confusion_matrix(y_ev, preds))
    eng = KitAwareVisionEngine()
    df = eng.analyze_match_window("data/raw/zim_v_chile_full.mp4", "Zimbabwe", "Chile", start_sec=3003, end_sec=3030, sample_fps=2.0, render_preview=False)["tracks"]
    wide = df[df["state"] != "CLOSEUP_CUT"]
    std_y = float(wide.groupby("time_sec")["y_m"].std().mean()) if len(wide) > 0 else 0.0
    cu_5010 = df[(df["time_sec"] >= 3008.5) & (df["time_sec"] <= 3011.5)]
    cu_rate = float((cu_5010["state"] == "CLOSEUP_CUT").mean()*100.0) if len(cu_5010) > 0 else 100.0
    print(f"=== 2. SPATIAL GEOMETRY BENCHMARK ===\nWide-Shot Lateral Spread (std_y): {std_y:.2f}m (Gate >= 8.5m)\nClose-Up Cut Rejection (50:09-50:11): {cu_rate:.1f}% (Gate >= 75.0%)")
    assert std_y >= 8.5 and cu_rate >= 75.0


    from src.models.spatial_cv.roboflow_pitch_detector import RoboflowPitchKeypointDetector
    rf = RoboflowPitchKeypointDetector()
    cx_g, z_g, gs_g, hm_g = rf.detect_landmarks(None, 50.0, "MIDFIELD", 0, {"calib_conf": 0.55})
    print(f"=== 3. ROBOFLOW .PT A/B LANDMARK READINESS ===\nActive Backend: {hm_g['landmark_src']} (weights={rf.weights_path}) / Pass Events Tracked: {eng.poss_graph.pass_count}")

if __name__ == "__main__":
    run_scientific_benchmark()
