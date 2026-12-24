import datetime
import numpy as np
import pandas as pd
import requests
import streamlit as st

# ==========================================
# 1. 網頁基本設定與模型 v4.0 權重
# ==========================================
st.set_page_config(page_title="NBA EV 預測模型 v4.3 即時自動儀表板", layout="wide")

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

TW_TZ = datetime.timezone(datetime.timedelta(hours=8))

STATUS_MAP = {
    "STATUS_SCHEDULED": "未開賽",
    "STATUS_IN_PROGRESS": "進行中",
    "STATUS_HALFTIME": "中場休息",
    "STATUS_END_PERIOD": "節間休息",
    "STATUS_FINAL": "已結束",
    "STATUS_POSTPONED": "延期",
}

# ==========================================
# 2. 即時 API：每天自動抓全聯盟傷兵名單（免金鑰）
# ==========================================
@st.cache_data(ttl=600)
def fetch_live_nba_injuries() -> dict[str, dict]:
    """從 ESPN 即時端點抓取全聯盟最新傷兵名單"""
    url = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries"
    team_injuries = {}
    try:
        resp = requests.get(url, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        for team_block in data.get("injuries", []):
            team_name = team_block.get("displayName", "")
            out_list = []
            dtd_list = []
            for item in team_block.get("injuries", []):
                athlete = item.get("athlete", {})
                p_name = athlete.get("shortName") or athlete.get("displayName", "")
                status = (item.get("status") or "").lower()
                if "out" in status:
                    out_list.append(p_name)
                elif "day-to-day" in status or "questionable" in status or "doubtful" in status:
                    dtd_list.append(p_name)
            team_injuries[team_name] = {
                "out": out_list,
                "dtd": dtd_list,
                "out_count": len(out_list),
                "dtd_count": len(dtd_list),
            }
    except Exception:
        pass
    return team_injuries

# ==========================================
# 3. 選用即時 API：The Odds API 即時莊家盤口與賠率
# ==========================================
@st.cache_data(ttl=600)
def fetch_the_odds_api(api_key: str) -> dict[tuple[str, str], dict]:
    """若側邊欄有填入免費 The Odds API Key，則自動抓即時讓分、大小分與真實小數賠率"""
    if not api_key:
        return {}
    url = "https://api.the-odds-api.com/v4/sports/basketball_nba/odds"
    params = {
        "apiKey": api_key,
        "regions": "us",
        "markets": "spreads,totals",
        "oddsFormat": "decimal",
    }
    odds_map = {}
    try:
        resp = requests.get(url, params=params, timeout=10)
        resp.raise_for_status()
        for game in resp.json():
            away = game.get("away_team", "")
            home = game.get("home_team", "")
            bookmakers = game.get("bookmakers", [])
            if not bookmakers:
                continue
            markets = bookmakers[0].get("markets", [])
            entry = {}
            for m in markets:
                if m.get("key") == "spreads":
                    for out in m.get("outcomes", []):
                        if out.get("name") == home:
                            entry["spread"] = float(out.get("point", 0.0))
                            entry["h_odds"] = float(out.get("price", 1.91))
                        elif out.get("name") == away:
                            entry["a_odds"] = float(out.get("price", 1.91))
                elif m.get("key") == "totals":
                    for out in m.get("outcomes", []):
                        if out.get("name") == "Over":
                            entry["total"] = float(out.get("point", 224.5))
                            entry["o_odds"] = float(out.get("price", 1.91))
                        elif out.get("name") == "Under":
                            entry["u_odds"] = float(out.get("price", 1.91))
            if entry:
                odds_map[(away, home)] = entry
    except Exception:
        pass
    return odds_map

# ==========================================
# 4. 即時 API：依「台灣日期」抓取每天賽程與 ESPN 盤口
# ==========================================
@st.cache_data(ttl=600)
def fetch_daily_nba_data(tw_date: datetime.date, odds_api_key: str) -> tuple[pd.DataFrame, str]:
    injuries_map = fetch_live_nba_injuries()
    live_odds_map = fetch_the_odds_api(odds_api_key)

    query_dates = [
        (tw_date - datetime.timedelta(days=1)).strftime("%Y%m%d"),
        tw_date.strftime("%Y%m%d"),
    ]
    seen_ids = set()
    rows = []
    err_msg = ""

    for d_str in query_dates:
        url = f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={d_str}"
        try:
            resp = requests.get(url, timeout=10)
            resp.raise_for_status()
            data = resp.json()

            for event in data.get("events", []):
                ev_id = event.get("id")
                if ev_id in seen_ids:
                    continue
                seen_ids.add(ev_id)

                raw_date = event.get("date", "")
                try:
                    utc_dt = datetime.datetime.fromisoformat(raw_date.replace("Z", "+00:00"))
                    tw_dt = utc_dt.astimezone(TW_TZ)
                except Exception:
                    continue

                if tw_dt.date() != tw_date:
                    continue

                comp = event["competitions"][0]
                competitors = comp["competitors"]
                home = next(c for c in competitors if c["homeAway"] == "home")
                away = next(c for c in competitors if c["homeAway"] == "away")

                home_name = home["team"]["displayName"]
                away_name = away["team"]["displayName"]

                status_name = comp.get("status", {}).get("type", {}).get("name", "")
                status_tw = STATUS_MAP.get(status_name, status_name or "未知")

                # 即時傷兵文字組合
                h_inj = injuries_map.get(home_name, {"out": [], "dtd": [], "out_count": 0, "dtd_count": 0})
                a_inj = injuries_map.get(away_name, {"out": [], "dtd": [], "out_count": 0, "dtd_count": 0})

                parts = []
                if a_inj["out"]:
                    parts.append(f"客缺:{','.join(a_inj['out'][:3])}")
                if h_inj["out"]:
                    parts.append(f"主缺:{','.join(h_inj['out'][:3])}")
                if a_inj["dtd"] or h_inj["dtd"]:
                    parts.append(f"待定:{len(a_inj['dtd'])+len(h_inj['dtd'])}人")
                injury_note = " | ".join(parts) if parts else "無重大缺陣回報"

                # 依缺陣人數估算初步陣容差（每缺1人約 -0.8，主隊減客隊；球星請手動加權）
                roster_diff = round((a_inj["out_count"] - h_inj["out_count"]) * 0.8, 1)

                # 優先使用 The Odds API 即時賠率，否則使用 ESPN 即時盤口
                o_info = live_odds_map.get((away_name, home_name), {})
                spread_line = o_info.get("spread", 0.0)
                total_line = o_info.get("total", 224.5)
                h_odds = o_info.get("h_odds", 1.91)
                a_odds = o_info.get("a_odds", 1.91)
                o_odds = o_info.get("o_odds", 1.91)
                u_odds = o_info.get("u_odds", 1.91)
                odds_source = "TheOddsAPI" if o_info else "ESPN"

                if not o_info and comp.get("odds"):
                    o = comp["odds"][0]
                    if o.get("overUnder") is not None:
                        total_line = float(o["overUnder"])
                    if o.get("spread") is not None:
                        spread_line = float(o["spread"])

                # 簡易戰績差（主隊勝率減客隊勝率）自動帶入近況差參考
                def get_win_pct(c_obj):
                    recs = c_obj.get("records", [])
                    if recs:
                        s = recs[0].get("summary", "0-0")
                        if "-" in s:
                            w, l = s.split("-")[:2]
                            total_g = int(w) + int(l)
                            if total_g > 0:
                                return int(w) / total_g
                    return 0.5

                win_diff = round((get_win_pct(home) - get_win_pct(away)) * 10.0, 2)

                rows.append({
                    "台灣時間": tw_dt.strftime("%m/%d %H:%M"),
                    "狀態": status_tw,
                    "盤口來源": odds_source,
                    "客隊": away_name,
                    "主隊": home_name,
                    "傷兵備註": injury_note,
                    "主隊讓分": spread_line,
                    "讓分主賠率": h_odds,
                    "讓分客賠率": a_odds,
                    "大小分盤口": total_line,
                    "大分賠率": o_odds,
                    "小分賠率": u_odds,
                    "主隊場均得分": 114.0,
                    "客隊場均得分": 114.0,
                    "進攻差(20%)": win_diff,
                    "防守差(20%)": 0.0,
                    "陣容差(20%)": roster_diff,
                    "近況差(10%)": win_diff,
                    "對位差(10%)": 0.0,
                    "節奏加成(8%)": 0.0,
                    "四要素差(7%)": 0.0,
                    "主客疲勞(5%)": 2.0,
                })
        except Exception as e:
            err_msg = str(e)

    if rows:
        df = pd.DataFrame(rows).sort_values(by="台灣時間").reset_index(drop=True)
        return df, err_msg

    empty_cols = [
        "台灣時間", "狀態", "盤口來源", "客隊", "主隊", "傷兵備註", "主隊讓分",
        "讓分主賠率", "讓分客賠率", "大小分盤口", "大分賠率", "小分賠率",
        "主隊場均得分", "客隊場均得分", "進攻差(20%)", "防守差(20%)", "陣容差(20%)",
        "近況差(10%)", "對位差(10%)", "節奏加成(8%)", "四要素差(7%)", "主客疲勞(5%)"
    ]
    return pd.DataFrame(columns=empty_cols), err_msg

# ==========================================
# 5. 核心數學：去水、EV、1/4 Kelly 與蒙地卡羅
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
    if edge >= 0.10:
        return "⚠️ 異常偏高(檢查數據)"
    elif edge >= 0.06:
        return "S（高信心）"
    elif edge >= 0.04:
        return "A（強推薦）"
    elif edge >= 0.03:
        return "B（正EV可考慮）"
    return "C（觀望）"

def run_batch_simulation(
    df: pd.DataFrame,
    n_sims: int,
    rating_scale: float,
    margin_std: float,
    total_std: float,
    edge_thresh: float,
    kelly_frac: float
) -> pd.DataFrame:
    rng = np.random.default_rng()
    results = []

    for _, row in df.iterrows():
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

            results.append({
                "台灣時間": row.get("台灣時間", ""),
                "賽事": matchup_title,
                "傷兵備註": row.get("傷兵備註", ""),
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
                "達標": "✅" if (edge >= edge_thresh and ev > 0) else ""
            })

    res_df = pd.DataFrame(results)
    return res_df.sort_values(by="Edge(%)", ascending=False).reset_index(drop=True)

# ==========================================
# 6. 介面佈局
# ==========================================
st.title("🏀 NBA EV 預測模型 v4.3 — 全自動即時盤口與傷兵儀表板")
st.caption("每天自動抓取：ESPN 即時賽程 + 全聯盟即時傷兵名單 ｜ 可選填 The Odds API 同步即時莊家賠率")

with st.sidebar:
    st.header("⚙️ 系統與即時連線設定")
    today_tw = datetime.datetime.now(TW_TZ).date()
    selected_date = st.date_input("選擇賽事日期（台灣時間）", today_tw)
    odds_api_key = st.text_input("The Odds API Key（選填）", type="password", help="填入免費申請的 API Key 即可自動抓即時莊家小數賠率；留空則使用 ESPN 即時盤口。")
    n_sims = st.select_slider("蒙地卡羅模擬次數", options=[10_000, 50_000, 100_000, 200_000], value=100_000)
    edge_thresh_pct = st.number_input("正 EV 門檻 Edge (%)", min_value=0.0, max_value=20.0, value=3.0, step=0.5)
    kelly_frac = st.selectbox("Kelly 注碼比例", options=[0.25, 0.5, 1.0], format_func=lambda x: f"{x} Kelly", index=0)
    st.divider()
    st.subheader("進階校準係數")
    rating_scale = st.slider("評分差縮放係數", 0.5, 2.5, 1.5, 0.1)
    margin_std = st.slider("分差標準差 (NBA 約 11~12)", 8.0, 16.0, 11.5, 0.5)
    total_std = st.slider("總分標準差 (NBA 約 16~18)", 12.0, 22.0, 16.5, 0.5)

if st.button("🔄 立即重新整理（賽程＋傷兵＋盤口）"):
    st.cache_data.clear()

base_df, fetch_err = fetch_daily_nba_data(selected_date, odds_api_key.strip())

if fetch_err:
    st.warning(f"連線 API 時出現狀況：{fetch_err}")
elif base_df.empty:
    st.info(f"台灣時間 {selected_date.strftime('%Y-%m-%d')} 目前查無 NBA 賽程。")
else:
    st.success(f"已即時更新台灣時間 {selected_date.strftime('%Y-%m-%d')} 共 {len(base_df)} 場賽事與最新傷兵名單。")

st.subheader("1️⃣ 每日即時賽程、傷兵與盤口表（可雙擊微調球星傷兵權重）")
edited_df = st.data_editor(base_df, num_rows="dynamic", use_container_width=True)

st.divider()

if st.button("🚀 執行 100,000 次蒙地卡羅模擬並產出總整理表", type="primary"):
    if edited_df.empty:
        st.warning("目前表格內沒有任何賽事。")
    else:
        with st.spinner("正在運算模擬與去水 EV..."):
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
            file_name=f"NBA_EV_v4_3_{selected_date.strftime('%Y%m%d')}.csv",
            mime="text/csv"
        )
