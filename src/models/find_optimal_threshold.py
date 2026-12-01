import sys
from pathlib import Path

# 프로젝트 루트 경로 자동 등록 (ModuleNotFoundError: No module named 'src' 방지)
ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import auc, precision_recall_curve

# 1. 검증 데이터 및 실제 학습된 Random Forest 모델 로드
features = pd.read_parquet(ROOT_DIR / "data/processed/features/model_features.parquet")
model = joblib.load(ROOT_DIR / "models/random_forest.joblib")

# 2. 검증 구간(validation) 중 모델 사용 가능한 행만 추출
val_df = features[
    (features["split"] == "validation") & (features["is_model_ready"])
].copy()

# 정답 라벨(1: 고교통량 위험, 0: 일반)
y_true = val_df["target_high_volume"].astype(int)

# 3. Random Forest 모델의 교통량 예측값 산출
pred_volume = model.predict(val_df)

# 예측된 교통량을 기준선(90백분위수)으로 나눈 위험 비율 (1.0 이상이면 경보)
y_score = pred_volume / val_df["high_traffic_threshold"]

# 4. 임계값(Threshold) 변화에 따른 Precision, Recall, F1-Score 계산
precisions, recalls, thresholds = precision_recall_curve(y_true, y_score)

# 전체 곡선 면적(PR-AUC) 계산
pr_auc = auc(recalls, precisions)

# F1-Score 계산 (0으로 나누기 방지 처리)
p_sub = precisions[:-1]
r_sub = recalls[:-1]
f1_scores = np.where((p_sub + r_sub) > 0, 2 * (p_sub * r_sub) / (p_sub + r_sub), 0.0)

curve_df = pd.DataFrame(
    {
        "threshold": thresholds,
        "precision": p_sub,
        "recall": r_sub,
        "f1": f1_scores,
    }
)

# 5. 기본 임계값 (1.0 = 기준선 100% 초과 시 경보) 성능 출력
default_idx = (curve_df["threshold"] - 1.0).abs().argmin()
default_row = curve_df.iloc[default_idx]

print("=" * 60)
print(f"모델 전체 PR-AUC : {pr_auc:.3f}")
print("=" * 60)
print("기존 Random Forest 기준 성능 (Threshold = 1.0000)")
print("=" * 60)
print(f"• Precision : {default_row['precision']:.3f}")
print(f"• Recall    : {default_row['recall']:.3f}")
print(f"• F1-Score  : {default_row['f1']:.3f}")
print("=" * 60)

# 6. Precision 70% 하한선 제약부 최적화
PRECISION_MIN_LIMIT = 0.70
valid_candidates = curve_df[curve_df["precision"] >= PRECISION_MIN_LIMIT]

if not valid_candidates.empty:
    best_row = valid_candidates.sort_values(
        by=["recall", "precision"], ascending=[False, False]
    ).iloc[0]

    print(f"\nPrecision 하한선 ({PRECISION_MIN_LIMIT*100:.0f}%) 제약부 최적화 결과")
    print("=" * 60)
    print(f"• 최적 비율 Threshold : {best_row['threshold']:.4f}")
    print(f"• 해당 임계값에서의 Precision : {best_row['precision']:.3f}")
    print(f"• 해당 임계값에서의 Recall    : {best_row['recall']:.3f}")
    print(f"• 해당 임계값에서의 F1-Score  : {best_row['f1']:.3f}")
    print("=" * 60)
    print(f"• F1-Score 변화 : {default_row['f1']:.3f} ➔ {best_row['f1']:.3f} ({best_row['f1'] - default_row['f1']:+.3f})")
    print("=" * 60)