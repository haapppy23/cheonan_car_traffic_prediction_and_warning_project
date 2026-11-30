import sys
from datetime import date, datetime, time, timedelta
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import api_client as api

DATA_START = date(2024, 1, 8)
DATA_END = date(2026, 8, 31)

st.set_page_config(page_title="천안 교통량 예측", page_icon="🚦", layout="centered")
st.title("천안시 스마트교차로 교통량 예측")
st.caption("선택한 접근로의 1시간 후 차량 통행량과 고교통량 위험 여부를 보여줍니다.")


@st.cache_data(ttl=300, show_spinner=False)
def load_locations(base_url: str) -> dict:
    return api.get_locations(base_url)


base_url = api.api_url()

try:
    api.check_health(base_url)
    st.success(f"예측 서버 연결됨 ({base_url})")
except api.ApiError as e:
    st.error(str(e))
    st.stop()

try:
    locations = load_locations(base_url)
except api.ApiError as e:
    st.error(str(e))
    st.stop()

col1, col2 = st.columns(2)
intersection = col1.selectbox("교차로", list(locations))
approach = col2.selectbox("접근로 (진입 방향)", locations[intersection],
                          format_func=api.approach_label)
st.caption("방향은 차량이 교차로로 들어오기 전에 있던 쪽입니다. 예: '남쪽에서 진입'은 교차로 남쪽 도로에서 들어오는 차량입니다.")

time_mode = st.radio(
    "예측 시각",
    ["기준 날짜·시각 직접 선택", "저장된 마지막 자료의 다음 시각"],
    horizontal=True,
)
target_timestamp = None
if time_mode == "기준 날짜·시각 직접 선택":
    d_col, h_col = st.columns(2)
    day = d_col.date_input("기준 날짜", value=DATA_END, min_value=DATA_START, max_value=DATA_END)
    hour = h_col.selectbox("기준 시각", list(range(24)), index=7, format_func=lambda h: f"{h:02d}시")
    target = datetime.combine(day, time(hour)) + timedelta(hours=1)
    target_timestamp = target.isoformat()
    st.caption(f"자료 기간: {DATA_START:%Y-%m-%d} ~ {DATA_END:%Y-%m-%d}. "
               f"{target:%Y-%m-%d %H}시 교통량을 예측합니다.")
else:
    st.warning("현재 시각이 아니라 저장된 마지막 자료(2026-08-31 23시)의 다음 시각인 "
               "2026-09-01 00시(자정)를 예측합니다. 출퇴근 시간을 보려면 '직접 선택'을 고르세요.")

if st.button("예측하기", type="primary", use_container_width=True):
    try:
        with st.spinner("예측 중..."):
            result = api.predict(intersection, approach, target_timestamp=target_timestamp, base_url=base_url)
    except api.ApiError as e:
        st.error(str(e))
        st.stop()

    st.subheader(f"{intersection} · {api.approach_label(approach)}")
    if result.target_time:
        st.markdown(f"**예측 대상 시각: {result.target_time.replace('T', ' ')[:16]}**")

    c1, c2 = st.columns(2)
    c1.metric("1시간 후 예상 교통량", f"{result.predicted_volume:,.0f} 대")
    c2.metric("고교통량 기준 (평소 상위 10%)", f"{result.threshold:,.0f} 대")
    c3, c4 = st.columns(2)
    c3.metric("고교통량 위험", "위험" if result.high_traffic_alert else "보통")
    c4.metric("위험 비율 (기준 대비)", f"{result.risk_score * 100:.0f}%",
              help="예상 교통량을 이 접근로의 고교통량 기준으로 나눈 값입니다. "
                   "100% 이상이면 고교통량 위험입니다. 발생 확률이 아닙니다.")

    if result.high_traffic_alert:
        st.warning("고교통량 위험: 예상 교통량이 이 접근로의 평소 상위 10% 수준을 넘습니다.")
    else:
        st.info("예상 교통량이 이 접근로의 평소 범위 안에 있습니다.")

    st.bar_chart(
        pd.DataFrame({"교통량(대/시간)": [result.predicted_volume, result.threshold]},
                     index=["1시간 후 예상", "고교통량 기준"]),
        horizontal=True, height=180,
    )

    if result.recent_traffic:
        st.subheader("최근 24시간 교통량 추세")
        trend = pd.DataFrame(
            {
                "실제 교통량": [point.volume for point in result.recent_traffic],
                "평상시 상한": [result.threshold] * len(result.recent_traffic),
            },
            index=pd.to_datetime(
                [point.timestamp for point in result.recent_traffic]
            ),
        )
        st.line_chart(trend, height=240)
        st.caption(
            "예측 직전 24시간의 실제 교통량과 학습 기간 상위 10% 기준을 비교합니다."
        )

    if result.major_factors:
        st.subheader("이번 예측의 주요 영향 변수")
        for factor in result.major_factors:
            direction = "높이는" if factor.effect == "increase" else "낮추는"
            st.write(
                f"{factor.label}: 예상 교통량을 약 "
                f"{abs(factor.contribution):,.0f}대 {direction} 방향으로 작용"
            )
        st.caption(
            "SHAP은 모델의 계산 근거를 설명하며 실제 원인과 결과를 증명하지 않습니다."
        )

st.divider()
st.caption("이 결과는 차량 통행량 기반의 고교통량 위험 신호이며, 속도·통행시간 자료가 없어 "
           "실제 정체를 확정하지 않습니다. 행사·사고 등 관측되지 않은 요인은 반영되지 않습니다.")