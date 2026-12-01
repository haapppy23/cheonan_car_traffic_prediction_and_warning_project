"""프로젝트의 시계열 검증 규칙(train/validation 분리)을 훼손하지 않으면서 
하이퍼파라미터 탐색 후 최적 설정으로 모델을 재학습하고 기존 Baseline 수치와 MAE/RMSE 오차 변화를 비교한다"""

import sys
import time
from pathlib import Path

# 프로젝트 루트 경로 자동 등록
ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import ParameterSampler

from src.models.random_forest import RandomForestTrafficModel
from src.models.train_ridge import select_ready_split

# 1. 검증 데이터 로드
features = pd.read_parquet(ROOT_DIR / "data/processed/features/model_features.parquet")
train_df = select_ready_split(features, "train")
val_df = select_ready_split(features, "validation")

# 2. 하이퍼파라미터 탐색 공간 정의
PARAM_GRID = {
    "n_estimators": [160, 240, 320],
    "max_depth": [12, 16, 20, 24],
    "min_samples_leaf": [1, 2, 4],
}

# Randomized Search 탐색 (4회 무작위 샘플링)
sampled_params = list(ParameterSampler(PARAM_GRID, n_iter=4, random_state=42))

print("=" * 70)
print("Random Forest 하이퍼파라미터 Randomized Search 진행 중...")
print("=" * 70)

# Baseline (기본 모델) 성능 평가
base_model = RandomForestTrafficModel().fit(train_df, train_df["target_volume"])
base_pred = base_model.predict(val_df)
base_mae = mean_absolute_error(val_df["target_volume"], base_pred)
base_rmse = root_mean_squared_error(val_df["target_volume"], base_pred)

print(f"기존 Baseline 성능 | MAE: {base_mae:.2f} | RMSE: {base_rmse:.2f}")
print("-" * 70)

best_mae = base_mae
best_model = base_model
best_param_set = "Baseline"

# 파라미터 조합별 평가
for i, params in enumerate(sampled_params, start=1):
    start_time = time.time()
    
    # 1. 모델 객체 생성
    model = RandomForestTrafficModel(**params)
    
    # 2. Scikit-Learn RandomForestRegressor 부분에 멀티프로세싱(n_jobs=-1) 주입
    if hasattr(model, "pipeline") and "random_forest" in model.pipeline.named_steps:
        model.pipeline.named_steps["random_forest"].set_params(n_jobs=-1)
    
    # 3. 학습 및 예측 진행
    model.fit(train_df, train_df["target_volume"])
    pred = model.predict(val_df)
    
    mae = mean_absolute_error(val_df["target_volume"], pred)
    rmse = root_mean_squared_error(val_df["target_volume"], pred)
    elapsed = time.time() - start_time
    
    print(f"Candidate {i}: {params} -> MAE: {mae:.2f}, RMSE: {rmse:.2f} ({elapsed:.1f}초)")