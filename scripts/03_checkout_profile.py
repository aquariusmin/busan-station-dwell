"""
03_checkout_profile.py
────────────────────────────────────────────────────────────
숙박 가설의 결정적 검증 — 일요일 오전 승차의 '시각'을 본다.

원리
────
같은 '오전 승차'라도 발생 시각이 성격을 가른다.
  · 통근·통학 : 07~09시에 첨예하게 집중
  · 숙박 체크아웃 : 10~12시에 완만하게 집중 (체크아웃 시각이 보통 11시)

따라서 일요일 오전 승차의 무게중심이 늦은 역일수록 숙박형이다.

    체크아웃지수 = 일요일 10~13시 승차 / 일요일 07~10시 승차

주말에 통근이 사라진 상태에서 이 비율이 높다면,
그 역의 아침 이탈은 출근이 아니라 '숙소를 떠나는 행위'다.
"""

import numpy as np
import pandas as pd
from pathlib import Path

RAW = Path("data/raw")
OUT = Path("data/processed")

HOURS = [f"{h:02d}시-{(h % 24) + 1:02d}시" for h in range(1, 25)]
COMMUTE = [7, 8, 9]        # 출근 첨두
CHECKOUT = [10, 11, 12]    # 체크아웃 첨두


def main() -> None:
    flow = pd.read_csv(RAW / "metro_hourly.csv", encoding="cp949")
    station = pd.read_csv(RAW / "15043686.csv", encoding="utf-16", sep="\t")

    long = flow.melt(
        id_vars=["역번호", "년월일", "요일", "구분"],
        value_vars=HOURS, var_name="시간대", value_name="인원",
    )
    long["hour"] = long["시간대"].str.slice(0, 2).astype(int)
    b = long[long["구분"] == "승차"]

    def idx(dows: list[str]) -> pd.Series:
        d = b[b["요일"].isin(dows)]
        c = d[d["hour"].isin(CHECKOUT)].groupby("역번호")["인원"].sum()
        m = d[d["hour"].isin(COMMUTE)].groupby("역번호")["인원"].sum()
        return c / m

    kpi = pd.read_csv(OUT / "station_kpi.csv")
    kpi["checkout_sun"] = idx(["일"]).reindex(kpi["역번호"]).values
    kpi["checkout_wed"] = idx(["화", "수", "목"]).reindex(kpi["역번호"]).values
    kpi["checkout_lift"] = kpi["checkout_sun"] / kpi["checkout_wed"]

    inflow = kpi[kpi["inflow_share"] > 0.5].dropna(subset=["checkout_sun"])
    med = inflow["checkout_sun"].median()
    print("=" * 74)
    print("■ 체크아웃 지수 — 일요일 오전 승차의 무게중심")
    print("=" * 74)
    print(f"유입형 {len(inflow)}개 역 · 일요일 체크아웃지수 중앙값 {med:.3f}")
    print(f"  (10~13시 승차 ÷ 07~10시 승차. 높을수록 늦은 시각에 떠남)\n")

    top = inflow.nlargest(12, "checkout_sun")[
        ["역사명", "노선명", "avg_dcr", "checkout_wed", "checkout_sun", "checkout_lift"]]
    top.columns = ["역명", "노선", "체류전환율", "평일지수", "일요일지수", "주말상승"]
    print("일요일 체크아웃지수 상위 12개 역")
    print(top.to_string(index=False, float_format=lambda x: f"{x:,.3f}"))

    hae = kpi[kpi["역사명"] == "해운대역"].iloc[0]
    pct = (inflow["checkout_sun"] < hae["checkout_sun"]).mean() * 100
    print(f"\n해운대역: 일요일지수 {hae['checkout_sun']:.3f} "
          f"→ 유입형 49개 역 중 상위 {100 - pct:.0f}% (백분위 {pct:.0f})")
    print(f"          평일지수 {hae['checkout_wed']:.3f} → 주말 상승 {hae['checkout_lift']:.2f}배")

    v = inflow.dropna(subset=["avg_dcr", "checkout_sun"])
    rho = float(np.corrcoef(v["avg_dcr"].rank(), v["checkout_sun"].rank())[0, 1])
    print(f"\n체류전환율 vs 일요일 체크아웃지수  Spearman ρ = {rho:+.4f}")

    # 해운대역 일요일 승차 시간대 프로파일
    h = b[(b["역번호"] == int(hae["역번호"]))]
    prof = h.pivot_table(index="hour", columns="요일", values="인원", aggfunc="mean")
    prof = prof.reindex(columns=["수", "토", "일"]).loc[6:14].round(0)
    prof.columns = ["평일(수)", "토요일", "일요일"]
    print("\n해운대역 시간대별 평균 승차")
    print(prof.to_string())

    kpi.to_csv(OUT / "station_kpi.csv", index=False, encoding="utf-8-sig")
    print(f"\n저장: {OUT / 'station_kpi.csv'} (체크아웃 지표 추가)")


if __name__ == "__main__":
    main()
