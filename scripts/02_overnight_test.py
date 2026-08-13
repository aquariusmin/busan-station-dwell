"""
02_overnight_test.py
────────────────────────────────────────────────────────────
해운대역 저(低)체류전환율의 원인 판별 — 숙박 가설 검증.

낮은 DCR은 세 가지 중 하나다.
  (A) 진짜 체류 실패      — 도착 후 곧 재승차하여 떠남
  (B) 수단 비대칭         — 철도로 와서 버스·택시로 이탈
  (C) 숙박에 따른 장기체류 — 당일 재승차하지 않고 이튿날 떠남
(C)라면 '체류 실패' 해석이 뒤집힌다.

■ 폐기한 설계 (교란 확인)
   '익일 오전 순유출 / 전일 마감 잔량' 회수율은 실패했다.
   목적지형 역의 오전 시간대는 출근 유입이 지배하여 순유출이 음수가 되고,
   반대로 주거지형 역은 출근 유출 때문에 회수율이 인위적으로 높게 나온다.
   실제로 상위권이 사직·온천장·구남 등 주거지형 역으로 채워졌다.
   → 이 지표는 '숙박'이 아니라 '통근 귀가'를 측정한다. 지표로 쓰지 않는다.

■ 채택한 설계 — 주말 증폭 지수
   관광 숙박과 통근 귀가를 가르는 것은 '요일'이다.
     · 주거지형 : 주민이 매일 귀가하므로 마감 잔량의 요일 차이가 작다
     · 관광숙박형: 금·토에 도착해 자고 가므로 마감 잔량이 주말에 급증한다

     주말증폭 = 평균(토 마감잔량비) / 평균(화·수·목 마감잔량비)
     체크아웃 = 일요일 오전 승차 / 평일 오전 승차

   두 지표가 함께 높으면 숙박 가설을 지지한다.
"""

import numpy as np
import pandas as pd
from pathlib import Path

RAW = Path("data/raw")
OUT = Path("data/processed")

HOURS = [f"{h:02d}시-{(h % 24) + 1:02d}시" for h in range(1, 25)]
MORNING = range(5, 12)
MIDWEEK = ["화", "수", "목"]

FOCUS = ["해운대역", "중동역", "동백역", "센텀시티역", "광안역",
         "서면역(1호선)", "남포역", "부산역", "장산역", "하단역", "사직역"]


def build() -> tuple[pd.DataFrame, pd.DataFrame]:
    flow = pd.read_csv(RAW / "metro_hourly.csv", encoding="cp949")
    station = pd.read_csv(RAW / "15043686.csv", encoding="utf-16", sep="\t")

    long = flow.melt(
        id_vars=["역번호", "년월일", "요일", "구분"],
        value_vars=HOURS, var_name="시간대", value_name="인원",
    )
    long["hour"] = long["시간대"].str.slice(0, 2).astype(int)
    w = (long.pivot_table(index=["역번호", "년월일", "요일", "hour"],
                          columns="구분", values="인원", aggfunc="sum")
         .reset_index().rename(columns={"승차": "board", "하차": "alight"}))
    w.columns.name = None
    w = w.sort_values(["역번호", "년월일", "hour"]).reset_index(drop=True)

    g = w.groupby(["역번호", "년월일"], sort=False)
    w["nrp_raw"] = g["alight"].cumsum() - g["board"].cumsum()
    w["nrp"] = w["nrp_raw"] - g["nrp_raw"].transform("min")
    return w, station


def main() -> None:
    w, station = build()

    gd = w.groupby(["역번호", "년월일", "요일"])
    day = gd.agg(alight=("alight", "sum")).reset_index()
    day["nrp_end"] = gd["nrp"].last().values
    day = day[day["alight"] > 500].copy()
    day["end_ratio"] = day["nrp_end"] / day["alight"]

    # ── 지표 1. 주말 증폭 지수 ────────────────────────────────
    sat = day[day["요일"] == "토"].groupby("역번호")["end_ratio"].mean()
    mid = day[day["요일"].isin(MIDWEEK)].groupby("역번호")["end_ratio"].mean()
    amp = (sat / mid).rename("weekend_amp")

    # ── 지표 2. 일요일 오전 체크아웃 승차 ─────────────────────
    mo = w[w["hour"].isin(MORNING)].groupby(["역번호", "년월일", "요일"])["board"].sum().reset_index()
    sun_m = mo[mo["요일"] == "일"].groupby("역번호")["board"].mean()
    mid_m = mo[mo["요일"].isin(MIDWEEK)].groupby("역번호")["board"].mean()
    checkout = (sun_m / mid_m).rename("sunday_checkout")

    kpi = pd.read_csv(OUT / "station_kpi.csv")
    kpi = kpi.merge(amp, on="역번호", how="left").merge(checkout, on="역번호", how="left")
    kpi["end_ratio"] = day.groupby("역번호")["end_ratio"].mean().reindex(kpi["역번호"]).values

    inflow = kpi[kpi["inflow_share"] > 0.5].dropna(subset=["weekend_amp", "sunday_checkout"])
    print("=" * 74)
    print("■ 숙박 가설 검증 — 주말 증폭 지수")
    print("=" * 74)
    print(f"유입형 역 {len(inflow)}개 · 주말증폭 중앙값 {inflow['weekend_amp'].median():.3f} "
          f"· 일요일체크아웃 중앙값 {inflow['sunday_checkout'].median():.3f}\n")

    show = kpi[kpi["역사명"].isin(FOCUS)][
        ["역사명", "노선명", "avg_dcr", "end_ratio", "weekend_amp", "sunday_checkout"]
    ].sort_values("weekend_amp", ascending=False)
    show.columns = ["역명", "노선", "체류전환율", "마감잔량비", "주말증폭", "일요일체크아웃"]
    print("주요 역 비교")
    print(show.to_string(index=False, float_format=lambda x: f"{x:,.3f}"))

    print("\n주말 증폭 상위 10개 역 (관광 숙박형 후보)")
    top = inflow.nlargest(10, "weekend_amp")[
        ["역사명", "노선명", "avg_dcr", "weekend_amp", "sunday_checkout"]]
    top.columns = ["역명", "노선", "체류전환율", "주말증폭", "일요일체크아웃"]
    print(top.to_string(index=False, float_format=lambda x: f"{x:,.3f}"))

    def rho(a, b):
        v = inflow[[a, b]].dropna()
        return float(np.corrcoef(v[a].rank(), v[b].rank())[0, 1])

    print(f"\n체류전환율 vs 주말증폭       Spearman ρ = {rho('avg_dcr', 'weekend_amp'):+.4f}")
    print(f"체류전환율 vs 일요일체크아웃  Spearman ρ = {rho('avg_dcr', 'sunday_checkout'):+.4f}")
    print("  음(−)이면 DCR이 낮은 역일수록 주말 숙박 신호가 강함 → 숙박 가설 지지")

    kpi.to_csv(OUT / "station_kpi.csv", index=False, encoding="utf-8-sig")
    print(f"\n저장: {OUT / 'station_kpi.csv'} (주말증폭·체크아웃 지표 추가)")


if __name__ == "__main__":
    main()
