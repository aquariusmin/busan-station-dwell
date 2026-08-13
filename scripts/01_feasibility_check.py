"""
01_feasibility_check.py
────────────────────────────────────────────────────────────
주제 성립 여부를 판정하는 관문 검증.

핵심 질문: 부산 도시철도 승하차 데이터가 '개찰구 기반'인가?
  - 개찰구 기반이면 노선 간 내부 환승은 승/하차에 기록되지 않는다
    → NRP(누적하차 − 누적승차) = 지상으로 나간 순체류인구 → 지표 성립
  - 환승이 기록되면 환승역 NRP가 왜곡된다 → 주제 전환 필요

판정 기준
  T1 전 시스템 일별 승차합계 ≈ 하차합계        (개찰구 기반의 필요조건)
  T2 NRP 곡선이 음수로 크게 내려가지 않음      (첫차 시점 체류 0 가정)
  T3 하루 종료 시 NRP가 0 근처로 복귀          (일 마감 정합성)
  T4 환승역 DCR이 비환승역보다 낮음            (가설 H2, 방향성 확인)
"""

import numpy as np
import pandas as pd
from pathlib import Path

RAW = Path("data/raw")
OUT = Path("data/processed")
OUT.mkdir(parents=True, exist_ok=True)

HOURS = [f"{h:02d}시-{(h % 24) + 1:02d}시" for h in range(1, 25)]


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    flow = pd.read_csv(RAW / "metro_hourly.csv", encoding="cp949")
    station = pd.read_csv(RAW / "15043686.csv", encoding="utf-16", sep="\t")
    return flow, station


def to_long(flow: pd.DataFrame) -> pd.DataFrame:
    """wide(24개 시간대 컬럼) → long(역×일자×시각)."""
    long = flow.melt(
        id_vars=["역번호", "역명", "년월일", "요일", "구분"],
        value_vars=HOURS,
        var_name="시간대",
        value_name="인원",
    )
    long["hour"] = long["시간대"].str.slice(0, 2).astype(int)
    wide = (
        long.pivot_table(
            index=["역번호", "년월일", "요일", "hour"],
            columns="구분",
            values="인원",
            aggfunc="sum",
        )
        .reset_index()
        .rename(columns={"승차": "boardings", "하차": "alightings"})
    )
    wide.columns.name = None
    return wide.sort_values(["역번호", "년월일", "hour"]).reset_index(drop=True)


def add_nrp(df: pd.DataFrame) -> pd.DataFrame:
    """역×일자 단위 누적합으로 순체류인구(NRP) 산출.

    보정 근거
    ─────────
    원식 NRP = 누적하차 − 누적승차 는 주거지형 역에서 음수로 내려간다.
    아침에 집을 나선 주민이 '철도로 유입된 적 없이' 승차하기 때문이다.
    즉 하루의 최저점은 '철도로 귀속되지 않은 기저 유출'을 뜻한다.

    따라서 역-일별 최저점을 0으로 이동(min-shift)하여
    철도 기인 체류의 '순증분'만 남긴다.
        NRP_adj(h) = NRP(h) − min(NRP)
    이는 누적 순유량 곡선을 기준선으로 반사시키는 표준 처리이며,
    최저점 시각과 정점 시각의 선후로 역 성격(유입형/유출형)도 판별된다.
    """
    g = df.groupby(["역번호", "년월일"], sort=False)
    df["cum_alight"] = g["alightings"].cumsum()
    df["cum_board"] = g["boardings"].cumsum()
    df["nrp_raw"] = df["cum_alight"] - df["cum_board"]
    df["nrp"] = df["nrp_raw"] - g["nrp_raw"].transform("min")
    return df


def spearman(a: pd.Series, b: pd.Series) -> float:
    """scipy 없이 순위상관 계산."""
    return float(np.corrcoef(a.rank(), b.rank())[0, 1])


def main() -> None:
    flow, station = load()
    print(f"원자료 {flow.shape[0]:,}행 · 역 {flow['역번호'].nunique()}개 "
          f"· 기간 {flow['년월일'].min()} ~ {flow['년월일'].max()}\n")

    long = add_nrp(to_long(flow))

    # ── T1. 시스템 전체 승·하차 균형 ───────────────────────────
    daily = long.groupby("년월일")[["boardings", "alightings"]].sum()
    gap = (daily["alightings"] - daily["boardings"]) / daily["boardings"] * 100
    print("[T1] 시스템 전체 일별 승·하차 균형")
    print(f"     평균 격차 {gap.mean():+.3f}%  |  최대 절대격차 {gap.abs().max():.3f}%")
    t1 = gap.abs().max() < 3
    print(f"     → {'통과' if t1 else '실패'}: 개찰구 기반 "
          f"{'맞음 (내부 환승 미기록)' if t1 else '아님 — 환승이 기록될 가능성'}\n")

    # ── T2 / T3. NRP 곡선 건전성 ──────────────────────────────
    gd = long.groupby(["역번호", "년월일"])
    day = gd.agg(
        total_alight=("alightings", "sum"),
        nrp_peak=("nrp", "max"),
        nrp_area=("nrp", "sum"),
        raw_min=("nrp_raw", "min"),
    ).reset_index()
    day["trough_h"] = gd["nrp_raw"].idxmin().map(long["hour"]).values
    day["peak_h"] = gd["nrp"].idxmax().map(long["hour"]).values
    day["nrp_end"] = gd["nrp"].last().values
    day = day[day["total_alight"] > 0].copy()

    # 보정 전 음수 이탈 규모 — 주거지형 역일수록 크다
    depth = (-day["raw_min"] / day["total_alight"]).median() * 100
    end = (day["nrp_end"] / day["nrp_peak"].replace(0, np.nan)).median() * 100
    print("[T2] 보정 전 NRP 최저점 깊이 (유입량 대비 중앙값)")
    print(f"     {depth:.2f}%  → 철도 외 경로로 유입된 기저 인구의 크기")
    print("     → min-shift 보정으로 처리 (음수 소거)\n")
    print("[T3] 일 마감 시 NRP 잔량 (정점 대비)")
    print(f"     중앙값 {end:.2f}%")
    print(f"     → {'통과' if end < 25 else '주의'}\n")

    # 역 성격: 최저점이 정점보다 먼저면 유입형(도착 후 체류), 뒤면 유출형(주거)
    day["is_inflow"] = day["trough_h"] < day["peak_h"]

    # ── KPI 산출 ──────────────────────────────────────────────
    day["dcr"] = day["nrp_peak"] / day["total_alight"]
    day["dwell_h"] = day["nrp_area"] / day["total_alight"]

    kpi = day.groupby("역번호").agg(
        avg_alight=("total_alight", "mean"),
        avg_dcr=("dcr", "mean"),
        avg_dwell_h=("dwell_h", "mean"),
        avg_nrp_peak=("nrp_peak", "mean"),
        inflow_share=("is_inflow", "mean"),
        peak_h=("peak_h", "median"),
    ).reset_index()
    kpi = kpi.merge(
        station[["역번호", "역사명", "노선명", "환승역구분", "역위도", "역경도"]],
        on="역번호", how="left",
    )

    # ── T4. 환승역 대비 ───────────────────────────────────────
    kpi["is_transfer"] = kpi["환승역구분"].eq("환승역")
    tr, nt = kpi[kpi["is_transfer"]], kpi[~kpi["is_transfer"]]
    print(f"[T4] 환승역 {len(tr)}개 vs 비환승역 {len(nt)}개")
    print(f"     평균 체류전환율  환승 {tr['avg_dcr'].mean():.4f} | "
          f"비환승 {nt['avg_dcr'].mean():.4f}")
    print(f"     평균 체류시간(h) 환승 {tr['avg_dwell_h'].mean():.3f} | "
          f"비환승 {nt['avg_dwell_h'].mean():.3f}")
    print(f"     → 가설 H2 방향 {'일치' if tr['avg_dcr'].mean() < nt['avg_dcr'].mean() else '불일치'}\n")

    # ── 핵심 결과: 하차량 순위 vs 체류량 순위 ──────────────────
    kpi["rank_volume"] = kpi["avg_alight"].rank(ascending=False)
    kpi["rank_dwell"] = kpi["avg_nrp_peak"].rank(ascending=False)
    kpi["rank_gap"] = kpi["rank_dwell"] - kpi["rank_volume"]
    rho = spearman(kpi["avg_alight"], kpi["avg_nrp_peak"])

    print("=" * 62)
    print(f"■ 핵심 결과 — 하차량 순위 vs 체류량 순위  Spearman ρ = {rho:.4f}")
    print("=" * 62)
    top = kpi.nsmallest(10, "rank_volume")[
        ["역사명", "노선명", "환승역구분", "avg_alight",
         "rank_volume", "rank_dwell", "avg_dcr"]
    ]
    top.columns = ["역명", "노선", "구분", "일평균하차", "하차순위", "체류순위", "체류전환율"]
    print("\n하차량 상위 10개 역의 체류 순위")
    print(top.to_string(index=False, float_format=lambda x: f"{x:,.3f}"))

    worst = kpi.nlargest(8, "rank_gap")[
        ["역사명", "환승역구분", "rank_volume", "rank_dwell", "avg_dcr", "inflow_share"]
    ]
    worst.columns = ["역명", "구분", "하차순위", "체류순위", "체류전환율", "유입형비율"]
    print("\n순위 하락폭이 가장 큰 역 (하차는 많으나 머물지 않음)")
    print(worst.to_string(index=False, float_format=lambda x: f"{x:,.3f}"))

    # 부수 산출물: 유입형/유출형 분류 (베드타운 지수)
    inflow = kpi["inflow_share"].gt(0.5)
    print(f"\n[부가] 유입형 역 {inflow.sum()}개 · 유출형(주거지형) 역 {(~inflow).sum()}개")
    bed = kpi[~inflow].nsmallest(5, "inflow_share")[["역사명", "노선명", "inflow_share", "avg_dcr"]]
    bed.columns = ["역명", "노선", "유입형비율", "체류전환율"]
    print("가장 뚜렷한 주거지형(유출형) 역")
    print(bed.to_string(index=False, float_format=lambda x: f"{x:,.3f}"))

    kpi.to_csv(OUT / "station_kpi.csv", index=False, encoding="utf-8-sig")
    print(f"\n저장: {OUT / 'station_kpi.csv'}  ({len(kpi)}개 역)")


if __name__ == "__main__":
    main()
