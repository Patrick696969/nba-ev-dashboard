import datetime
import numpy as np
import pandas as pd
import requests
import streamlit as st

# ==========================================
# 1. 網頁基本設定與模型 v4.0 權重
# ==========================================
st.set_page_config(page_title="NBA EV 預測模型 v4.0 儀表板", layout="wide")

WEIGHTS = {
    "off_rtg": 0.20,      # 進攻效率
    "def_rtg": 0.20,      # 防守效率
    "roster": 0.20,       # 陣容完整度（傷病/輪休調整）
    "recent_form": 0.10,  # 近期狀態
    "matchup": 0.10,      # 對位優勢
    "pace": 0.08,         # 比賽節奏
    "four_factors": 0.07, # 四要素
    "home_fatigue": 0.05  # 主客場與疲勞
}

# ==========================================
# 2. 免費 API：抓取 ESPN 公開當日 NBA 賽程與盤口
# ==========================================
@st.cache_data(ttl=600)  # 快取 10 分鐘，避免重複請求
def fetch_espn_nba_schedule(date_str: str) -> pd.DataFrame:
    """從 ESPN 公開端點抓取指定日期的賽程與預設盤口（date_str 格式: YYYYMMDD）"""
    url = f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={date_str}"
    rows = []
    try:
        resp = requests.get(url, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        for event in data.get("events", []):
            comp = event["competitions"][0]
            competitors = comp["competitors"]
            home = next(c for c in competitors if c["homeAway"] == "home")
            away = next(c for c in competitors if c["homeAway"] == "away")

            home_name = home["team"]["displayName"]
            away_name = away["team"]["displayName"]

            # 嘗試讀取 ESPN 內建參考盤口（若無則帶入預設值）
            spread_line = -2.5
            total_line = 224.5
            odds_list = comp.get("odds", [])
            if odds_list:
                o = odds_list[0]
                if "overUnder" in o and o["overUnder"] is not None:
                    total_line = float(o["overUnder"])
                if "spread" in o and o["spread"] is not None:
                    spread_line = float(o["spread"])

            rows.append({
                "客隊": away_name,
                "主隊": home_name,
                "主隊讓分": spread_line,
                "讓分主賠率": 1.90,
                "讓分客賠率": 1.90,
                "大小分盤口": total_line,
                "大分賠率": 1.90,
                "小分賠率": 1.90,
                "主隊場均得分": 114.0,
                "客隊場均得分": 113.5,
                # 以下為雙方 8 項權重的淨差值（正值利好主隊，負值利好客隊；可直接於介面微調）
                "進攻差(20%)": 0.0,
                "防守差(20%)": 0.0,
                "陣容差(20%)": 0.0,
                "近況差(10%)": 0.0,
                "對位差(10%)": 0.0,
                "節奏加成(8%)": 0.0,
                "四要素差(7%)": 0.0,
                "主客疲勞(5%)": 2.0,  # 預設主場微幅優勢
            })
    except Exception as e:
        st.warning(f"抓取 ESPN 賽程時發生狀況，已改為顯示範例賽事（原因：{e}）")

    if not rows:
        rows = [
            {
                "客隊": "Houston Rockets", "主隊": "Philadelphia 76ers",
                "主隊讓分": -2.5, "讓分主賠率": 1.90, "讓分客賠率": 1.90,
                "大小分盤口": 224.5, "大分賠率": 1.90, "小分賠率": 1.90,
                "主隊場均得分": 114.5, "客隊場均得分": 116.0,
                "進攻差(20%)": -0.7, "防守差(20%)": 0.5, "陣容差(20%)": 3.5,
                "近況差(10%)": 1.0, "對位差(10%)": 1.5, "節奏加成(8%)": 2.0,
                "四要素差(7%)": 0.4, "主客疲勞(5%)": 2.5,
            },
            {
                "客隊": "New Orleans Pelicans", "主隊": "Oklahoma City Thunder",
                "主隊讓分": -12.5, "讓分主賠率": 1.90, "讓分客賠率": 1.90,
                "大小分盤口": 226.0, "大分賠率": 1.90, "小分賠率": 1.90,
                "主隊場均得分": 119.0, "客隊場均得分": 108.5,
                "進攻差(20%)": 4.5, "防守差(20%)": 6.0, "陣容差(20%)": 5.0,
                "近況差(10%)": 3.5, "對位差(10%)": 4.0, "節奏加成(8%)": 1.0,
                "四要素差(7%)": 3.0, "主客疲勞(5%)": 2.5,
            }
        ]
    return pd.DataFrame(rows)

# ==========================================
# 3. 核心數學：去水、EV、1/4 Kelly 與蒙地卡羅
# ==========================================
def devig_odds(odds_a: float, odds_b: float) -> tuple[float, float]:
    imp_a = 1.0 / odds_a
    imp_b = 1.0 / odds_b
    total_imp = imp_a + imp_b
    return imp_a / total_imp, imp_b / total_imp

def calc_ev_kelly(p_model: float, odds: float, kelly_frac: float = 0.25) -> tuple[float, float]:
    b = odds - 1.0
    q = 1.0 - p_model
    ev = (p_model * b) - q
    full_kelly = max(0.0, (b * p_model - q) / b)
    return ev, full_kelly * kelly_frac

def confidence_grade(edge: float) -> str:
    if edge >= 0.08:
        return "S（高信心）"
    elif edge >= 0.05:
        return "A（強推薦）"
    elif edge >= 0.03:
        return "B（正EV可考慮）"
    return "C（觀望）"

def run_batch_simulation(df: pd.DataFrame, n_sims: int, rating_scale: float, margin_std: float, total_std: float, edge_thresh: float, kelly_frac: float) -> pd.DataFrame:
    rng = np.random.default_rng(20261224)
    results = []

    for _, row in df.iterrows():
        # 計算綜合淨勝分加成
        weighted_diff = (
            float(row["進攻差(20%)"]) * WEIGHTS["off_rtg"]
            + float(row["防守差(20%)"]) * WEIGHTS["def_rtg"]
            + float(row["陣容差(20%)"]) * WEIGHTS["roster"]
            + float(row["近況差(10%)"]) * WEIGHTS["recent_form"]
            + float(row["對位差(10%)"]) * WEIGHTS["matchup"]
            + float(row["節奏加成(8%)"]) * WEIGHTS["pace"]
            + float(row["四要素差(7%)"]) * WEIGHTS["four_factors"]
            + float(row["主客疲勞(5%)"]) * WEIGHTS["home_fatigue"]
        )

        expected_margin = weighted_diff * rating_scale
        expected_total = float(row["主隊場均得分"]) + float(row["客隊場均得分"]) + float(row["節奏加成(8%)"]) * 0.8
        exp_home_pts = (expected_total + expected_margin) / 2.0
        exp_away_pts = (expected_total - expected_margin) / 2.0

        # 蒙地卡羅模擬
        sim_margins = rng.normal(loc=expected_margin, scale=margin_std, size=n_sims)
        sim_totals = rng.normal(loc=expected_total, scale=total_std, size=n_sims)

        spread_line = float(row["主隊讓分"])
        total_line = float(row["大小分盤口"])

        p_home = float(np.mean(sim_margins + spread_line > 0))
        p_away = float(np.mean(sim_margins + spread_line < 0))
        p_over = float(np.mean(sim_totals > total_line))
        p_under = float(np.mean(sim_totals < total_line))

        fair_home, fair_away = devig_odds(float(row["讓分主賠率"]), float(row["讓分客賠率"]))
        fair_over, fair_under = devig_odds(float(row["大分賠率"]), float(row["小分賠率"]))

        matchup_title = f"{row['客隊']} @ {row['主隊']}"
        pred_score = f"{exp_away_pts:.1f} - {exp_home_pts:.1f}"

        candidates = [
            ("讓分", f"{row['主隊']} {spread_line:+}", p_home, fair_home, float(row["讓分主賠率"])),
            ("讓分", f"{row['客隊']} {-spread_line:+}", p_away, fair_away, float(row["讓分客賠率"])),
            ("大小", f"大分 > {total_line}", p_over, fair_over, float(row["大分賠率"])),
            ("大小", f"小分 < {total_line}", p_under, fair_under, float(row["小分賠率"])),
        ]

        for mkt_type, pick, p_mod, p_fair, odds in candidates:
            edge = p_mod - p_fair
            ev, kelly = calc_ev_kelly(p_mod, odds, kelly_frac)
            # 統計顯著性簡易檢核（以標準誤估算 Z 值）
            se = np.sqrt(p_mod * (1 - p_mod) / n_sims)
            z_score = edge / se if se > 0 else 0
            sig = "顯著" if z_score >= 1.96 else "不顯著"

            results.append({
                "賽事": matchup_title,
                "預測比分": pred_score,
                "盤口類型": mkt_type,
                "建議標的": pick,
                "賠率": round(odds, 2),
                "模型勝率(%)": round(p_mod * 100, 2),
                "去水公平(%)": round(p_fair * 100, 2),
                "Edge(%)": round(edge * 100, 2),
                "EV(%)": round(ev * 100, 2),
                "建議注碼(%)": round(kelly * 100, 2),
                "信心分級": confidence_grade(edge),
                "模擬顯著性": sig,
                "達標": "✅" if (edge >= edge_thresh and ev > 0) else ""
            })

    res_df = pd.DataFrame(results)
    return res_df.sort_values(by="Edge(%)", ascending=False).reset_index(drop=True)

# ==========================================
# 4. 介面佈局（側邊欄參數 + 主畫面編輯表與總表）
# ==========================================
st.title("🏀 NBA EV 預測模型 v4.0 — 全自動分析儀表板")
st.caption("權重：進攻20% | 防守20% | 陣容20% | 近況10% | 對位10% | 節奏8% | 四要素7% | 主客疲勞5%")

with st.sidebar:
    st.header("⚙️ 系統與模擬參數")
    selected_date = st.date_input("選擇賽事日期", datetime.date.today())
    n_sims = st.select_slider("蒙地卡羅模擬次數", options=[10_000, 50_000, 100_000, 200_000], value=100_000)
    edge_thresh_pct = st.number_input("正 EV 門檻 Edge (%)", min_value=0.0, max_value=20.0, value=3.0, step=0.5)
    kelly_frac = st.selectbox("Kelly 注碼比例", options=[0.25, 0.5, 1.0], format_func=lambda x: f"{x} Kelly", index=0)
    st.divider()
    st.subheader("進階校準係數")
    rating_scale = st.slider("評分差縮放係數", 0.5, 2.5, 1.2, 0.1)
    margin_std = st.slider("分差標準差 (NBA 約 11~12)", 8.0, 16.0, 11.5, 0.5)
    total_std = st.slider("總分標準差 (NBA 約 16~18)", 12.0, 22.0, 16.5, 0.5)

date_str = selected_date.strftime("%Y%m%d")
if st.button("🔄 從 ESPN API 重新載入當日賽程與盤口"):
    st.cache_data.clear()

base_df = fetch_espn_nba_schedule(date_str)

st.subheader("1️⃣ 賽程與權重輸入表（可直接雙擊格子修改數字或新增場次）")
st.markdown("提示：盤口與賠率可填入你手上的莊家數字；8 項權重欄位代表 **主隊減客隊的淨優勢**（例如客隊主力輪休，`陣容差(20%)` 填 `+4.0`）。")
edited_df = st.data_editor(base_df, num_rows="dynamic", use_container_width=True)

st.divider()

if st.button("🚀 執行 100,000 次蒙地卡羅模擬並產出總整理表", type="primary"):
    with st.spinner("正在運算所有賽事模擬與去水 EV..."):
        out_df = run_batch_simulation(
            edited_df,
            n_sims=n_sims,
            rating_scale=rating_scale,
            margin_std=margin_std,
            total_std=total_std,
            edge_thresh=edge_thresh_pct / 100.0,
            kelly_frac=kelly_frac
        )

    qualified = out_df[out_df["達標"] == "✅"]
    col1, col2, col3 = st.columns(3)
    col1.metric("總分析標的數", len(out_df))
    col2.metric("達標正 EV 標的", len(qualified))
    top_edge = out_df["Edge(%)"].max() if not out_df.empty else 0
    col3.metric("今日最高 Edge", f"{top_edge:+.2f}%")

    st.subheader("2️⃣ 全場次分析總整理表（已依 Edge 由高至低排序）")
    st.dataframe(out_df, use_container_width=True, height=450)

    csv_data = out_df.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        label="📥 下載總整理表 (CSV / Excel 可開)",
        data=csv_data,
        file_name=f"NBA_EV_v4_{date_str}.csv",
        mime="text/csv"
    )
    st.info("備註：標示「模擬顯著」僅代表在目前輸入參數與模擬次數下誤差範圍小；實戰前仍須人工確認賽前 30 分鐘最新傷兵與輪休名單。")
