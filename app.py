import datetime
import json
import os
import numpy as np
import pandas as pd
import requests
import streamlit as st

# ==========================================
# 1. 網頁基本設定與高對比深色專業籃球風格 (CSS)
# ==========================================
st.set_page_config(
    page_title="NBA EV 數據模擬分析儀表板 v4.6",
    page_icon="🏀",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
/* 主背景 */
.stApp {
    background: radial-gradient(circle at top right, rgba(255, 107, 0, 0.16), transparent 40%),
                radial-gradient(circle at bottom left, rgba(255, 140, 0, 0.10), transparent 35%),
                linear-gradient(135deg, #0b0f19 0%, #111827 50%, #171f32 100%);
}

/* 一般文字為亮色 */
h1, h2, h3, h4, label, .stMarkdown p, div[data-testid="stCaptionContainer"] {
    color: #f3f4f6 !important;
}

/* 日期框、密碼框等所有輸入框 -> 深色字配白底，清楚不隱形 */
input, div[data-baseweb="input"] input, div[data-baseweb="select"] div {
    color: #111827 !important;
    background-color: #ffffff !important;
}

/* 提示框 (st.info / st.success / st.warning) -> 文字強制深色 */
div[data-testid="stAlert"] p, div[data-testid="stAlert"] div {
    color: #111827 !important;
    font-weight: 600;
}

/* 側邊欄深色化 */
section[data-testid="stSidebar"] {
    background-color: #0d121f !important;
    border-right: 1px solid rgba(255, 107, 0, 0.25);
}
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] p {
    color: #ffffff !important;
}

/* 數據指標卡片 */
div[data-testid="stMetric"] {
    background: rgba(255, 255, 255, 0.08) !important;
    border: 1px solid rgba(255, 107, 0, 0.35) !important;
    border-radius: 10px;
    padding: 12px 16px;
}
div[data-testid="stMetricLabel"] p { color: #fdba74 !important; font-weight: 600; }
div[data-testid="stMetricValue"] div { color: #ffffff !important; font-weight: 800; }

/* 一般按鈕 */
div.stButton > button:not([kind="primary"]) {
    background-color: #1f2937 !important;
    color: #ffffff !important;
    border: 1px solid rgba(255, 107, 0, 0.5) !important;
    border-radius: 8px;
}
div.stButton > button:not([kind="primary"]):hover {
    background-color: #374151 !important;
    border-color: #ff6b00 !important;
}

/* 主按鈕（橘色漸層） */
div.stButton > button[kind="primary"] {
    background: linear-gradient(90deg, #ff6b00, #ea580c) !important;
    border: none !important;
    color: #ffffff !important;
    font-weight: 700;
    border-radius: 8px;
    padding: 0.6rem 1.2rem;
}

/* 摺疊選單標題 */
details summary {
    background-color: #1e293b !important;
    color: #fdba74 !important;
    border-radius: 8px;
    border: 1px solid rgba(255, 107, 0, 0.35);
}

/* 分頁標籤 */
button[data-baseweb="tab"] p { color: #cbd5e1 !important; font-weight: 600; font-size: 15px; }
button[data-baseweb="tab"][aria-selected="true"] p { color: #ff6b00 !important; }

/* 頂部標題橫幅 */
.nba-header {
    background: linear-gradient(90deg, rgba(255, 107, 0, 0.22) 0%, rgba(17, 24, 39, 0.88) 100%);
    border-left: 6px solid #ff6b00;
    border-radius: 12px;
    padding: 20px 24px;
    margin-bottom: 20px;
}
.nba-header h1 { margin: 0; font-size: 28px; font-weight: 800; color: #ffffff !important; }
.nba-header p { margin: 6px 0 0 0; color: #fdba74 !important; font-size: 14px; }
</style>

<div class="nba-header">
    <h1>🏀 NBA EV 數據模擬分析儀表板 <span style="font-size:16px; color:#fb923c;">v4.6 REAL-STATS</span></h1>
    <p>真實場均得失分（PPG/OPP PPG）・即時傷兵與盤口・100,000 次蒙地卡羅模擬・滿 20 場自動校準</p>
</div>
""", unsafe_allow_html=True)

# 底層 8 項全域權重（維持不動）
WEIGHTS = {
    "off_rtg": 0.20,
    "def_rtg": 0.20,
    "roster": 0.20,
    "recent_form": 0.10,
    "matchup": 0.10,
    "pace": 0.08,
    "four_factors": 0.07,
    "home_fatigue": 0.05
}

TW_TZ = datetime.timezone(datetime.timedelta(hours=8))
LOG_FILE = "predictions_log.json"
CONFIG_FILE = "model_config.json"

STATUS_MAP = {
    "STATUS_SCHEDULED": "未開賽",
    "STATUS_IN_PROGRESS": "進行中",
    "STATUS_HALFTIME": "中場休息",
    "STATUS_END_PERIOD": "節間休息",
    "STATUS_FINAL": "已結束",
    "STATUS_POSTPONED": "延期",
}

def load_json(path, default):
    if not os.path.exists(path):
        return default
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default

def save_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

# 讀取目前外掛總分修正值設定（適用所有例行賽）
model_cfg = load_json(CONFIG_FILE, {"global_total_adj": 0.0, "sample_count": 0})
TOTAL_ADJ = float(model_cfg.get("global_total_adj", 0.0))
SAMPLE_COUNT = int(model_cfg.get("sample_count", 0))

# ==========================================
# 2. 安全讀取後台 Secrets 與雙權限判斷
# ==========================================
ODDS_API_KEY = st.secrets.get("ODDS_API_KEY", "")
ADMIN_CODE = st.secrets.get("ADMIN_CODE", "")
USER_CODE = st.secrets.get("USER_CODE", "")

with st.sidebar:
    st.header("🔑 管理員登入")
    input_admin = st.text_input("輸入管理員密碼（一般用戶請忽略）", type="password")
    is_admin = bool(ADMIN_CODE and input_admin == ADMIN_CODE)

    if is_admin:
        st.success("✅ 已開啟：管理員完整權限")
        rating_scale = st.slider("評分差縮放係數", 0.5, 2.5, 1.5, 0.1)
        margin_std = st.slider("分差標準差", 8.0, 16.0, 11.5, 0.5)
        total_std = st.slider("總分標準差", 12.0, 22.0, 16.5, 0.5)

        st.divider()
        st.subheader("📈 自動校準狀態（全賽事）")
        st.metric("累積已結算場數", f"{SAMPLE_COUNT} / 20 場")
        st.metric("當前總分修正值", f"{TOTAL_ADJ:+.2f} 分")
        st.caption("累積滿 20 場後，復盤時會自動微調此數字並套用到下次模擬。")
    else:
        rating_scale, margin_std, total_std = 1.5, 11.5, 16.5

if USER_CODE and not is_admin:
    u_pwd = st.text_input("🔐 請輸入會員存取密碼", type="password")
    if u_pwd != USER_CODE:
        st.info("請輸入授權密碼後繼續。")
        st.stop()

# ==========================================
# 3. 即時資料抓取（真實場均得失分 + 傷兵 + Odds API）
# ==========================================
@st.cache_data(ttl=3600)
def fetch_nba_team_stats() -> dict[str, dict]:
    """
    免費抓取 ESPN NBA 戰績表，取得各隊本季真實場均得分 (ppg) 與場均失分 (oppg)。
    鍵值為球隊全名 (displayName，例如 'Los Angeles Lakers')。
    """
    url = "https://site.api.espn.com/apis/v2/sports/basketball/nba/standings"
    stats_map = {}
    try:
        resp = requests.get(url, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        for conf in data.get("children", []):
            entries = conf.get("standings", {}).get("entries", [])
            for entry in entries:
                team_name = entry.get("team", {}).get("displayName", "")
                if not team_name:
                    continue
                ppg = 114.0
                oppg = 114.0
                for s in entry.get("stats", []):
                    name = s.get("name")
                    if name == "avgPointsFor" and s.get("value") is not None:
                        ppg = float(s["value"])
                    elif name == "avgPointsAgainst" and s.get("value") is not None:
                        oppg = float(s["value"])
                stats_map[team_name] = {
                    "ppg": round(ppg, 1),
                    "oppg": round(oppg, 1),
                }
    except Exception:
        pass
    return stats_map

@st.cache_data(ttl=600)
def fetch_live_nba_injuries() -> dict[str, dict]:
    url = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries"
    team_injuries = {}
    try:
        resp = requests.get(url, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        for team_block in data.get("injuries", []):
            team_name = team_block.get("displayName", "")
            out_list, dtd_list = [], []
            for item in team_block.get("injuries", []):
                athlete = item.get("athlete", {})
                p_name = athlete.get("shortName") or athlete.get("displayName", "")
                status = (item.get("status") or "").lower()
                if "out" in status:
                    out_list.append(p_name)
                elif any(k in status for k in ("day-to-day", "questionable", "doubtful")):
                    dtd_list.append(p_name)
            team_injuries[team_name] = {
                "out": out_list,
                "dtd": dtd_list,
                "out_count": len(out_list),
            }
    except Exception:
        pass
    return team_injuries

@st.cache_data(ttl=600)
def fetch_the_odds_api(api_key: str) -> dict[tuple[str, str], dict]:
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
            away, home = game.get("away_team", ""), game.get("home_team", "")
            bookmakers = game.get("bookmakers", [])
            if not bookmakers:
                continue
            entry = {}
            for m in bookmakers[0].get("markets", []):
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

@st.cache_data(ttl=600)
def fetch_daily_nba_data(tw_date: datetime.date) -> tuple[pd.DataFrame, str, bool]:
    team_stats = fetch_nba_team_stats()
    stats_loaded = len(team_stats) > 0
    injuries_map = fetch_live_nba_injuries()
    live_odds_map = fetch_the_odds_api(ODDS_API_KEY)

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
                    tw_dt = datetime.datetime.fromisoformat(raw_date.replace("Z", "+00:00")).astimezone(TW_TZ)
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
                status_tw = STATUS_MAP.get(comp.get("status", {}).get("type", {}).get("name", ""), "未知")

                # 讀取本季真實場均得分與失分（抓不到才退回 114.0）
                h_stat = team_stats.get(home_name, {"ppg": 114.0, "oppg": 114.0})
                a_stat = team_stats.get(away_name, {"ppg": 114.0, "oppg": 114.0})

                # 依雙方真實攻守對位算出基準分
                home_base = round((h_stat["ppg"] + a_stat["oppg"]) / 2.0, 1)
                away_base = round((a_stat["ppg"] + h_stat["oppg"]) / 2.0, 1)

                # 進攻差：主隊得分 - 客隊得分；防守差：客隊失分 - 主隊失分
                off_diff = round(h_stat["ppg"] - a_stat["ppg"], 2)
                def_diff = round(a_stat["oppg"] - h_stat["oppg"], 2)

                # 依兩隊場均總分相對聯盟基準 (~228) 推估節奏加成
                pace_bonus = round(((home_base + away_base) - 228.0) * 0.25, 2)

                h_inj = injuries_map.get(home_name, {"out": [], "dtd": [], "out_count": 0})
                a_inj = injuries_map.get(away_name, {"out": [], "dtd": [], "out_count": 0})
                parts = []
                if a_inj["out"]:
                    parts.append(f"客缺:{','.join(a_inj['out'][:3])}")
                if h_inj["out"]:
                    parts.append(f"主缺:{','.join(h_inj['out'][:3])}")
                if a_inj["dtd"] or h_inj["dtd"]:
                    parts.append(f"待定:{len(a_inj['dtd'])+len(h_inj['dtd'])}人")
                injury_note = " | ".join(parts) if parts else "無重大缺陣回報"

                roster_diff = round((a_inj["out_count"] - h_inj["out_count"]) * 0.8, 1)

                o_info = live_odds_map.get((away_name, home_name), {})
                spread_line = o_info.get("spread", 0.0)
                total_line = o_info.get("total", 224.5)
                h_odds = o_info.get("h_odds", 1.91)
                a_odds = o_info.get("a_odds", 1.91)
                o_odds = o_info.get("o_odds", 1.91)
                u_odds = o_info.get("u_odds", 1.91)
                odds_source = "即時賠率" if o_info else "ESPN參考"

                if not o_info and comp.get("odds"):
                    o = comp["odds"][0]
                    if o.get("overUnder") is not None:
                        total_line = float(o["overUnder"])
                    if o.get("spread") is not None:
                        spread_line = float(o["spread"])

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
                    "主隊基準分": home_base,
                    "客隊基準分": away_base,
                    "進攻差": off_diff,
                    "防守差": def_diff,
                    "陣容差": roster_diff,
                    "近況差": win_diff,
                    "對位差": 0.0,
                    "節奏加成": pace_bonus,
                    "四要素差": 0.0,
                    "主客疲勞": 2.0,
                })
        except Exception as e:
            err_msg = str(e)

    if rows:
        return pd.DataFrame(rows).sort_values(by="台灣時間").reset_index(drop=True), err_msg, stats_loaded

    empty_cols = [
        "台灣時間", "狀態", "盤口來源", "客隊", "主隊", "傷兵備註", "主隊讓分",
        "讓分主賠率", "讓分客賠率", "大小分盤口", "大分賠率", "小分賠率",
        "主隊基準分", "客隊基準分", "進攻差", "防守差", "陣容差",
        "近況差", "對位差", "節奏加成", "四要素差", "主客疲勞"
    ]
    return pd.DataFrame(columns=empty_cols), err_msg, stats_loaded

def fetch_final_scores(tw_date: datetime.date) -> dict[str, dict]:
    query_dates = [
        (tw_date - datetime.timedelta(days=1)).strftime("%Y%m%d"),
        tw_date.strftime("%Y%m%d"),
    ]
    scores = {}
    for d_str in query_dates:
        url = f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={d_str}"
        try:
            resp = requests.get(url, timeout=10)
            resp.raise_for_status()
            for event in resp.json().get("events", []):
                raw_date = event.get("date", "")
                tw_dt = datetime.datetime.fromisoformat(raw_date.replace("Z", "+00:00")).astimezone(TW_TZ)
                if tw_dt.date() != tw_date:
                    continue
                comp = event["competitions"][0]
                if comp["status"]["type"]["state"] != "post":
                    continue
                competitors = comp["competitors"]
                home = next(c for c in competitors if c["homeAway"] == "home")
                away = next(c for c in competitors if c["homeAway"] == "away")
                key = f"{away['team']['displayName']} @ {home['team']['displayName']}"
                scores[key] = {
                    "away_score": int(away["score"]),
                    "home_score": int(home["score"]),
                }
        except Exception:
            pass
    return scores

# ==========================================
# 4. 機率模擬引擎（自動套用全賽事總分修正值）
# ==========================================
def devig_odds(odds_a: float, odds_b: float) -> tuple[float, float]:
    imp_a, imp_b = 1.0 / odds_a, 1.0 / odds_b
    total = imp_a + imp_b
    return imp_a / total, imp_b / total

def calc_ev_kelly(p_model: float, odds: float, kelly_frac: float = 0.25) -> tuple[float, float]:
    b = odds - 1.0
    q = 1.0 - p_model
    ev = (p_model * b) - q
    full_kelly = max(0.0, (b * p_model - q) / b)
    return ev, full_kelly * kelly_frac

def confidence_grade(edge: float) -> str:
    if edge >= 0.10:
        return "⚠️ 差異過大(請複查)"
    elif edge >= 0.06:
        return "高評估差異"
    elif edge >= 0.04:
        return "中高差異"
    elif edge >= 0.03:
        return "正向參考"
    return "觀望"

def run_batch_simulation(
    df: pd.DataFrame, r_scale: float, m_std: float, t_std: float,
    global_total_adj: float = 0.0, n_sims: int = 100_000
) -> pd.DataFrame:
    rng = np.random.default_rng()
    results = []

    for _, row in df.iterrows():
        weighted_diff = (
            float(row["進攻差"]) * WEIGHTS["off_rtg"]
            + float(row["防守差"]) * WEIGHTS["def_rtg"]
            + float(row["陣容差"]) * WEIGHTS["roster"]
            + float(row["近況差"]) * WEIGHTS["recent_form"]
            + float(row["對位差"]) * WEIGHTS["matchup"]
            + float(row["節奏加成"]) * WEIGHTS["pace"]
            + float(row["四要素差"]) * WEIGHTS["four_factors"]
            + float(row["主客疲勞"]) * WEIGHTS["home_fatigue"]
        )

        expected_margin = weighted_diff * r_scale
        expected_total = float(row["主隊基準分"]) + float(row["客隊基準分"]) + float(row["節奏加成"]) * 0.8 + global_total_adj
        exp_home_pts = (expected_total + expected_margin) / 2.0
        exp_away_pts = (expected_total - expected_margin) / 2.0

        sim_margins = rng.normal(loc=expected_margin, scale=m_std, size=n_sims)
        sim_totals = rng.normal(loc=expected_total, scale=t_std, size=n_sims)

        spread_line, total_line = float(row["主隊讓分"]), float(row["大小分盤口"])
        p_home = float(np.mean(sim_margins + spread_line > 0))
        p_away = float(np.mean(sim_margins + spread_line < 0))
        p_over = float(np.mean(sim_totals > total_line))
        p_under = float(np.mean(sim_totals < total_line))

        fair_home, fair_away = devig_odds(float(row["讓分主賠率"]), float(row["讓分客賠率"]))
        fair_over, fair_under = devig_odds(float(row["大分賠率"]), float(row["小分賠率"]))

        matchup_title = f"{row['客隊']} @ {row['主隊']}"
        pred_score = f"{exp_away_pts:.1f} - {exp_home_pts:.1f}"

        candidates = [
            ("讓分", f"{row['主隊']} {spread_line:+}", "home_spread", spread_line, p_home, fair_home, float(row["讓分主賠率"])),
            ("讓分", f"{row['客隊']} {-spread_line:+}", "away_spread", -spread_line, p_away, fair_away, float(row["讓分客賠率"])),
            ("大小", f"大分 > {total_line}", "over", total_line, p_over, fair_over, float(row["大分賠率"])),
            ("大小", f"小分 < {total_line}", "under", total_line, p_under, fair_under, float(row["小分賠率"])),
        ]

        for mkt_type, pick, side_code, line_val, p_mod, p_fair, odds in candidates:
            edge = p_mod - p_fair
            ev, kelly = calc_ev_kelly(p_mod, odds, 0.25)
            results.append({
                "台灣時間": row.get("台灣時間", ""),
                "賽事": matchup_title,
                "傷兵備註": row.get("傷兵備註", ""),
                "模擬比分": pred_score,
                "盤口類型": mkt_type,
                "評估方向": pick,
                "side_code": side_code,
                "line_val": line_val,
                "exp_total": round(expected_total, 1),
                "參考賠率": round(odds, 2),
                "模擬機率(%)": round(p_mod * 100, 2),
                "去水機率(%)": round(p_fair * 100, 2),
                "Edge(%)": round(edge * 100, 2),
                "理論EV(%)": round(ev * 100, 2),
                "1/4 Kelly(%)": round(kelly * 100, 2),
                "評估分級": confidence_grade(edge),
                "正EV參考": "✅" if (edge >= 0.03 and ev > 0) else ""
            })

    return pd.DataFrame(results).sort_values(by="Edge(%)", ascending=False).reset_index(drop=True)

# ==========================================
# 5. 雙分頁介面：每日分析為主、賽後復盤自動校準
# ==========================================
tab_daily, tab_review = st.tabs(["🔥 每日分析（主畫面）", "🔄 賽後復盤 / 自動校準"])

# --- 分頁 1：每日分析 ---
with tab_daily:
    col_a, col_b = st.columns([2, 1])
    with col_a:
        today_tw = datetime.datetime.now(TW_TZ).date()
        selected_date = st.date_input("📅 選擇賽事日期（台灣時間）", today_tw, key="daily_date")
    with col_b:
        if is_admin:
            st.write("")
            st.write("")
            if st.button("🔄 [管理員] 強制刷新 API 快取"):
                st.cache_data.clear()

    base_df, fetch_err, stats_loaded = fetch_daily_nba_data(selected_date)

    if fetch_err:
        st.warning("目前資料源連線暫時不穩，請稍後再試。")
    elif base_df.empty:
        st.info(f"台灣時間 {selected_date.strftime('%Y-%m-%d')} 目前查無賽程。")
    else:
        source_tag = "即時盤口已連線" if ODDS_API_KEY else "ESPN 參考盤口模式"
        stats_tag = "真實場均得失分已載入" if stats_loaded else "預設基準分模式(114.0)"
        st.success(f"已更新 {selected_date.strftime('%Y-%m-%d')} 共 {len(base_df)} 場賽事｜{source_tag}｜{stats_tag}")

        if is_admin:
            with st.expander("🛠️ [管理員] 編輯盤口、傷兵與 8 項權重", expanded=True):
                edited_df = st.data_editor(base_df, num_rows="dynamic", use_container_width=True)
        else:
            edited_df = base_df
            st.dataframe(
                base_df[["台灣時間", "狀態", "客隊", "主隊", "傷兵備註", "主隊讓分", "大小分盤口"]],
                use_container_width=True
            )

        if st.button("🚀 執行 100,000 次模擬分析", type="primary", use_container_width=True):
            with st.spinner("運算模擬中..."):
                out_df = run_batch_simulation(
                    edited_df, rating_scale, margin_std, total_std,
                    global_total_adj=TOTAL_ADJ, n_sims=100_000
                )

            logs = load_json(LOG_FILE, {})
            date_key = selected_date.strftime("%Y-%m-%d")
            best_picks = out_df.sort_values("Edge(%)", ascending=False).drop_duplicates(subset=["賽事"]).to_dict("records")
            logs[date_key] = best_picks
            save_json(LOG_FILE, logs)

            display_cols = [
                "台灣時間", "賽事", "傷兵備註", "模擬比分", "盤口類型", "評估方向",
                "參考賠率", "模擬機率(%)", "去水機率(%)", "Edge(%)", "理論EV(%)",
                "1/4 Kelly(%)", "評估分級", "正EV參考"
            ]
            display_df = out_df[display_cols]

            qualified = out_df[out_df["正EV參考"] == "✅"]
            m1, m2, m3 = st.columns(3)
            m1.metric("總評估標的", len(out_df))
            m2.metric("正向 EV 參考數", len(qualified))
            m3.metric("最高模型差異 (Edge)", f"{out_df['Edge(%)'].max():+.2f}%")

            st.subheader("📊 全場次模擬結果總表（依 Edge 排序）")
            st.dataframe(display_df, use_container_width=True, height=450)

            csv_data = display_df.to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                "📥 下載分析報表 (CSV)",
                data=csv_data,
                file_name=f"NBA_EV_{selected_date.strftime('%Y%m%d')}.csv",
                mime="text/csv"
            )

# --- 分頁 2：賽後復盤與滿 20 場自動微調 ---
with tab_review:
    st.subheader("🔄 賽後一鍵復盤與滿 20 場自動校準")
    st.caption("底層 8 項權重維持不動；系統將追蹤所有已結算例行賽的總分誤差，累積滿 20 場後自動微調總分修正值。")

    r_date = st.date_input("📅 選擇要復盤的台灣日期", datetime.datetime.now(TW_TZ).date(), key="review_date")
    if st.button("執行當日自動復盤 / 結算 / 校準", type="primary"):
        logs = load_json(LOG_FILE, {})
        date_key = r_date.strftime("%Y-%m-%d")
        day_picks = logs.get(date_key, [])

        if not day_picks:
            st.info(f"尚無 {date_key} 的模擬存檔紀錄。請先在「每日分析」按一次模擬分析。")
        else:
            with st.spinner("正在自動抓取 ESPN 完賽比分..."):
                final_scores = fetch_final_scores(r_date)

            if not final_scores:
                st.warning("目前抓不到這天的已完賽比分，請確認比賽是否已經結束。")
            else:
                wins, total = 0, 0
                updated_log = False

                for p in day_picks:
                    sc = final_scores.get(p["賽事"])
                    if not sc:
                        continue
                    total += 1
                    actual_total = sc["away_score"] + sc["home_score"]
                    actual_margin = sc["home_score"] - sc["away_score"]
                    diff_total = actual_total - float(p["exp_total"])

                    p["actual_away"] = sc["away_score"]
                    p["actual_home"] = sc["home_score"]
                    p["diff_total"] = round(diff_total, 2)
                    updated_log = True

                    side = p["side_code"]
                    line = float(p["line_val"])
                    if side == "over":
                        hit = actual_total > line
                    elif side == "under":
                        hit = actual_total < line
                    elif side == "home_spread":
                        hit = (actual_margin + line) > 0
                    else:
                        hit = (-actual_margin + line) > 0

                    if hit:
                        wins += 1
                    badge = "✅ 過盤" if hit else "❌ 未過"

                    if abs(actual_margin) >= 25:
                        review = f"出現 {abs(actual_margin)} 分極端分差，屬於無法事前預測的單場崩盤（黑天鵝場）。"
                    elif hit:
                        review = f"模型方向正確，總分誤差 {diff_total:+.1f} 分。"
                    else:
                        review = f"盤口方向未過（實際總分 {actual_total} / 預估 {p['exp_total']}），建議賽前留意臨場傷兵異動。"

                    with st.expander(f"{badge} | {p['賽事']} — {p['評估方向']}（Edge {p['Edge(%)']:+.2f}%）", expanded=True):
                        st.markdown(f"**當初模擬：** 預估比分 `{p['模擬比分']}`｜模擬機率 `{p['模擬機率(%)']}%`｜理論 EV `{p['理論EV(%)']}%`")
                        st.markdown(f"**傷兵背景：** {p['傷兵備註']}")
                        st.markdown(f"**實際比分：** `{sc['away_score']} - {sc['home_score']}`（總分 {actual_total}）")
                        st.markdown(f"**賽後檢討：** {review}")

                if updated_log:
                    logs[date_key] = day_picks
                    save_json(LOG_FILE, logs)

                if total > 0:
                    st.success(f"📊 {date_key} 結算完成：**{wins} 過 {total - wins}**（勝率 **{(wins/total)*100:.1f}%**）")

                valid_diffs = []
                for day_list in logs.values():
                    for item in day_list:
                        if item.get("diff_total") is not None and item.get("actual_home") is not None:
                            margin = abs(int(item["actual_home"]) - int(item["actual_away"]))
                            if margin < 25:
                                valid_diffs.append(float(item["diff_total"]))

                new_cfg = load_json(CONFIG_FILE, {"global_total_adj": 0.0, "sample_count": 0})
                new_cfg["sample_count"] = len(valid_diffs)

                if len(valid_diffs) >= 20:
                    avg_err = sum(valid_diffs) / len(valid_diffs)
                    step = max(-0.5, min(0.5, avg_err * 0.2))
                    new_cfg["global_total_adj"] = round(float(new_cfg["global_total_adj"]) + step, 2)
                    save_json(CONFIG_FILE, new_cfg)
                    st.success(
                        f"🎯 已累積 **{len(valid_diffs)} 場**有效樣本（平均誤差 {avg_err:+.2f} 分），"
                        f"已自動將全賽事總分修正值微調為 **{new_cfg['global_total_adj']:+.2f} 分**！"
                    )
                else:
                    save_json(CONFIG_FILE, new_cfg)
                    st.info(f"目前累積已結算有效樣本：**{len(valid_diffs)} / 20 場**（達標後將自動微調總分修正值）。")

st.divider()
st.caption("⚠️ 免責聲明：本工具所呈現之數據、模擬勝率與理論期望值（EV）僅供體育數據研究與統計機率參考，不構成任何投資或投注建議，亦不保證任何結果。")
