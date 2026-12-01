"""4개 모델(RandomForest, XGBoost, HistGB, CatBoost) 임계값 최적화 코드"""
# 🔍 4대 모델 원본 평가 로직 기반 기존 성능(1.0) 및 Precision 70% 최적화 비교

import sys
from pathlib import Path

# 프로젝트 루트 경로 자동 등록
ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve

# 1. 검증 데이터 로드
features = pd.read_parquet(ROOT_DIR / "data/processed/features/model_features.parquet")
val_df = features[(features["split"] == "validation") & (features["is_model_ready"])].copy()

y_true = val_df["target_high_volume"].astype("int8").to_numpy()
threshold_base = val_df["high_traffic_threshold"].to_numpy(dtype="float64")

# 2. 4대 핵심 모델 지정 (Ridge 제외)
model_files = {
    "RandomForest": "random_forest.joblib",
    "XGBoost": "xgboost.joblib",
    "HistGB": "hist_gradient_boosting.joblib",
    "CatBoost": "catboost.joblib",
}

results = []
PRECISION_MIN_LIMIT = 0.70

print("=" * 80)
print("🔍 4대 모델 원본 평가 로직 기반 기존 성능(1.0) 및 Precision 70% 최적화 비교")
print("=" * 80)

for name, filename in model_files.items():
    model_path = ROOT_DIR / f"models/{filename}"
    
    if not model_path.exists():
        print(f"⚠️ {name} 모델 파일({filename})이 models/ 폴더에 존재하지 않습니다.")
        continue

    model = joblib.load(model_path)
    pred_volume = np.asarray(model.predict(val_df), dtype="float64").reshape(-1)

    # 원본 evaluation 로직과 동일하게 risk_score 계산 (예측 교통량 / 접근로별 기준값)
    risk_score = pred_volume / threshold_base

    # 원본과 동일한 PR-AUC 계산 (average_precision_score)
    pr_auc_val = average_precision_score(y_true, risk_score)

    # Threshold 변화에 따른 Precision, Recall 계산
    precisions, recalls, thresholds = precision_recall_curve(y_true, risk_score)

    p_sub = precisions[:-1]
    r_sub = recalls[:-1]
    f1_scores = np.where((p_sub + r_sub) > 0, 2 * (p_sub * r_sub) / (p_sub + r_sub), 0.0)

    curve_df = pd.DataFrame({
        "threshold": thresholds,
        "precision": p_sub,
        "recall": r_sub,
        "f1": f1_scores
    })

    # 1) 기존 임계값 (1.0000 = 기준선 100% 초과 시 경보) 성능
    def_idx = (curve_df["threshold"] - 1.0).abs().argmin()
    def_row = curve_df.iloc[def_idx]

    # 2) Precision 70% 하한 조건 만족 최적 임계값 탐색
    valid_candidates = curve_df[curve_df["precision"] >= PRECISION_MIN_LIMIT]
    if not valid_candidates.empty:
        best_row = valid_candidates.sort_values(by=["recall", "precision"], ascending=[False, False]).iloc[0]
        opt_thresh = best_row["threshold"]
        opt_prec = best_row["precision"]
        opt_rec = best_row["recall"]
        opt_f1 = best_row["f1"]
    else:
        opt_thresh, opt_prec, opt_rec, opt_f1 = np.nan, np.nan, np.nan, np.nan

    results.append({
        "Model": name,
        "PR-AUC": f"{pr_auc_val:.3f}",
        "Base Prec": f"{def_row['precision']:.3f}",
        "Base Rec": f"{def_row['recall']:.3f}",
        "Base F1": f"{def_row['f1']:.3f}",
        "Opt Thresh": f"{opt_thresh:.4f}",
        "Opt Prec": f"{opt_prec:.3f}",
        "Opt Rec": f"{opt_rec:.3f}",
        "Opt F1": f"{opt_f1:.3f}",
        "Rec Gain": f"{opt_rec - def_row['recall']:+.3f}"
    })

# 결과 출력
if results:
    res_df = pd.DataFrame(results)
    print(res_df.to_string(index=False))
else:
    print("평가할 모델 파일이 없습니다.")
print("=" * 80)