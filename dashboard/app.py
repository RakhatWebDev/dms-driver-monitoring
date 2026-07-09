"""DMS Dashboard — панель диспетчера.
Читает events.db, который пишет main.py. Запускать ПАРАЛЛЕЛЬНО с main.py:

    streamlit run dashboard/app.py

Автообновление раз в секунду.
"""
import os
import sqlite3
import sys
import time
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from translations import EVENT_RU, STATUS_RU

DB_PATH = "events.db"

STATUS_NUM = {"GREEN": 0, "YELLOW": 1, "RED": 2}
STATUS_COLOR = {"GREEN": "#3fd96b", "YELLOW": "#ffd633", "RED": "#ff4d4d"}


def fatigue_score(metrics: pd.DataFrame, events: pd.DataFrame) -> int:
    """Композитный Fatigue Score 0-100 по последним ~2 мин данных.
    0 = бодр, 100 = критическое состояние.
    Составляющие: PERCLOS (50%), доля времени в YELLOW/RED (30%),
    свежие события усталости — микросны/зевки (20%)."""
    if not len(metrics):
        return 0
    tail = metrics.tail(120)

    perclos_norm = min(float(tail["perclos"].iloc[-1]) / 0.25, 1.0)

    status_num = tail["status"].map(STATUS_NUM).fillna(0)
    status_share = float(status_num.mean()) / 2.0  # 0..1

    ev_norm = 0.0
    if len(events):
        recent = events.head(50)
        n_micro = (recent["type"] == "MICROSLEEP").sum()
        n_yawn = recent["type"].isin(["YAWN", "YAWN_YELLOW"]).sum()
        ev_norm = min((n_micro * 0.5 + n_yawn * 0.2), 1.0)

    return int(round(100 * (0.5 * perclos_norm + 0.3 * status_share + 0.2 * ev_norm)))

st.set_page_config(page_title="DMS — панель диспетчера", page_icon="🚚",
                   layout="wide")

# --- стили: тёмная приборная панель ---
st.markdown("""
<style>
.stApp { background: #0e1117; }
.status-box {
    padding: 18px; border-radius: 12px; text-align: center;
    font-size: 42px; font-weight: 800; letter-spacing: 2px;
    font-family: 'Segoe UI', sans-serif;
}
.metric-label { color: #8b949e; font-size: 13px; text-transform: uppercase; }
.metric-value { color: #e6edf3; font-size: 30px; font-weight: 700; }
.event-red { color: #ff4d4d; font-weight: 700; }
.event-yellow { color: #ffd633; font-weight: 700; }
</style>
""", unsafe_allow_html=True)

STATUS_STYLE = {
    "GREEN":  ("background:#0f3d1e; color:#3fd96b;", "ВОДИТЕЛЬ В НОРМЕ"),
    "YELLOW": ("background:#4a3d00; color:#ffd633;", "ВНИМАНИЕ: УТОМЛЕНИЕ"),
    "RED":    ("background:#4a0d0d; color:#ff4d4d;", "ОПАСНОСТЬ"),
}


@st.cache_resource
def get_conn():
    return sqlite3.connect(DB_PATH, check_same_thread=False)


def load(conn):
    metrics = pd.read_sql_query(
        "SELECT ts, perclos, ear, blink_rate, status FROM metrics "
        "ORDER BY id DESC LIMIT 180", conn)
    events = pd.read_sql_query(
        "SELECT ts, type, severity, snapshot FROM events "
        "ORDER BY id DESC LIMIT 12", conn)
    summary = pd.read_sql_query(
        "SELECT type, COUNT(*) AS n FROM events GROUP BY type ORDER BY n DESC", conn)
    return metrics.iloc[::-1], events, summary


st.title("🚚 DMS — панель диспетчера")

if not os.path.exists(DB_PATH):
    st.warning("events.db не найден. Запусти main.py — база создастся автоматически.")
    st.stop()

conn = get_conn()
metrics, events, summary = load(conn)

score = fatigue_score(metrics, events)

# --- верхняя строка: статус + Fatigue Score + ключевые метрики ---
col_status, col_gauge, c1, c2, c3 = st.columns([2, 2, 1, 1, 1])

cur_status = metrics["status"].iloc[-1] if len(metrics) else "GREEN"
style, label = STATUS_STYLE.get(cur_status, STATUS_STYLE["GREEN"])
col_status.markdown(
    f'<div class="status-box" style="{style}">{STATUS_RU.get(cur_status, cur_status)}<br>'
    f'<span style="font-size:16px">{label}</span></div>',
    unsafe_allow_html=True)

gauge = go.Figure(go.Indicator(
    mode="gauge+number",
    value=score,
    title={"text": "Индекс усталости", "font": {"size": 15, "color": "#8b949e"}},
    number={"font": {"size": 40, "color": "#e6edf3"}},
    gauge={
        "axis": {"range": [0, 100], "tickcolor": "#8b949e"},
        "bar": {"color": "#4da3ff"},
        "steps": [
            {"range": [0, 30], "color": "#0f3d1e"},
            {"range": [30, 60], "color": "#4a3d00"},
            {"range": [60, 100], "color": "#4a0d0d"},
        ],
        "threshold": {"line": {"color": "#ff4d4d", "width": 3},
                      "thickness": 0.8, "value": 60},
    },
))
gauge.update_layout(height=170, margin=dict(l=25, r=25, t=35, b=5),
                    paper_bgcolor="rgba(0,0,0,0)", font_color="#e6edf3")
col_gauge.plotly_chart(gauge, use_container_width=True,
                       config={"displayModeBar": False})

if len(metrics):
    last = metrics.iloc[-1]
    c1.markdown(f'<div class="metric-label">PERCLOS</div>'
                f'<div class="metric-value">{last["perclos"]:.2f}</div>',
                unsafe_allow_html=True)
    c2.markdown(f'<div class="metric-label">EAR</div>'
                f'<div class="metric-value">{last["ear"]:.3f}</div>',
                unsafe_allow_html=True)
    c3.markdown(f'<div class="metric-label">Моргания/мин</div>'
                f'<div class="metric-value">{last["blink_rate"]:.0f}</div>',
                unsafe_allow_html=True)

st.divider()

# --- график PERCLOS + сводка ---
g1, g2 = st.columns([3, 1])
with g1:
    st.subheader("PERCLOS (доля времени с закрытыми глазами)")
    if len(metrics) > 1:
        pm = metrics.copy()
        pm["t"] = pd.to_datetime(pm["ts"])
        pc = go.Figure()
        pc.add_trace(go.Scatter(x=pm["t"], y=pm["perclos"], mode="lines",
                                line=dict(color="#4da3ff", width=2),
                                name="PERCLOS", hoverinfo="y+x"))
        pc.add_hline(y=0.15, line_color="#ffd633", line_width=1,
                     line_dash="dash", annotation_text="ВНИМАНИЕ",
                     annotation_font_color="#ffd633")
        pc.add_hline(y=0.25, line_color="#ff4d4d", line_width=1,
                     line_dash="dash", annotation_text="ОПАСНОСТЬ",
                     annotation_font_color="#ff4d4d")
        pc.update_layout(
            height=260, margin=dict(l=10, r=10, t=10, b=10),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            xaxis=dict(color="#8b949e", showgrid=False, tickformat="%H:%M:%S"),
            yaxis=dict(color="#8b949e", gridcolor="#21262d",
                       range=[0, max(0.35, float(pm["perclos"].max()) * 1.1)]),
            showlegend=False,
        )
        st.plotly_chart(pc, use_container_width=True,
                        config={"displayModeBar": False})
    else:
        st.info("Накапливаю данные…")

with g2:
    st.subheader("За сессию")
    if len(summary):
        for _, row in summary.iterrows():
            st.markdown(f"**{EVENT_RU.get(row['type'], row['type'])}** — {row['n']}")
        all_events_df = pd.read_sql_query(
            "SELECT ts AS time, type, severity, snapshot FROM events ORDER BY id", conn)
        all_events_df["type_ru"] = all_events_df["type"].map(
            lambda t: EVENT_RU.get(t, t))
        st.download_button(
            "Скачать отчёт (CSV)",
            all_events_df.to_csv(index=False).encode("utf-8-sig"),
            file_name="dms_report.csv",
            mime="text/csv",
        )
    else:
        st.markdown("Нарушений нет")

st.divider()

# --- таймлайн смены: полоса статусов + маркеры событий ---
st.subheader("Таймлайн смены")
full_metrics = pd.read_sql_query(
    "SELECT ts, status FROM metrics ORDER BY id", conn)
if len(full_metrics) > 1:
    full_metrics["t"] = pd.to_datetime(full_metrics["ts"])
    tl = go.Figure()
    tl.add_trace(go.Bar(
        x=full_metrics["t"],
        y=[1] * len(full_metrics),
        marker_color=[STATUS_COLOR.get(s, "#3fd96b")
                      for s in full_metrics["status"]],
        marker_line_width=0,
        width=1000 * 60,          # немного шире шага, чтобы не было щелей
        hovertext=full_metrics["status"].map(lambda s: STATUS_RU.get(s, s)),
        hoverinfo="text+x",
        showlegend=False,
    ))
    ev_df = pd.read_sql_query(
        "SELECT ts, type, severity FROM events ORDER BY id", conn)
    if len(ev_df):
        ev_df["t"] = pd.to_datetime(ev_df["ts"])
        tl.add_trace(go.Scatter(
            x=ev_df["t"],
            y=[1.25] * len(ev_df),
            mode="markers",
            marker=dict(symbol="triangle-down", size=13,
                        color=[STATUS_COLOR.get(s, "#ffd633")
                               for s in ev_df["severity"]]),
            hovertext=[f'{EVENT_RU.get(t, t)} — {ts}'
                       for t, ts in zip(ev_df["type"], ev_df["ts"])],
            hoverinfo="text",
            showlegend=False,
        ))
    tl.update_layout(
        height=170, margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        yaxis=dict(visible=False, range=[0, 1.8]),
        xaxis=dict(color="#8b949e", showgrid=False, tickformat="%H:%M"),
        bargap=0,
    )
    st.plotly_chart(tl, use_container_width=True,
                    config={"displayModeBar": False})
    st.caption("Зелёный — норма, жёлтый — внимание, красный — опасность. "
               "Треугольники — зафиксированные события.")
else:
    st.info("Накапливаю данные для таймлайна…")

st.divider()

# --- лента событий со снапшотами ---
st.subheader("Последние события")
if len(events):
    cols = st.columns(4)
    for i, (_, ev) in enumerate(events.iterrows()):
        with cols[i % 4]:
            css = "event-red" if ev["severity"] == "RED" else "event-yellow"
            st.markdown(
                f'<span class="{css}">{EVENT_RU.get(ev["type"], ev["type"])}</span><br>'
                f'<small style="color:#8b949e">{ev["ts"]}</small>',
                unsafe_allow_html=True)
            snap = ev["snapshot"]
            if isinstance(snap, str) and snap and Path(snap).exists():
                st.image(snap, use_container_width=True)
else:
    st.markdown("Событий пока нет")

# --- автообновление раз в секунду ---
time.sleep(1)
st.rerun()
