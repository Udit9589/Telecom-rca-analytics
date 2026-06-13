import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os, sys, json

sys.path.insert(0, os.path.dirname(__file__))
from env_loader import load_local_env

load_local_env()

from rca_engine import (build_rca_report, detect_offenders, get_neighbors,
                        cell_alarms, KPI_THRESHOLDS, haversine_km, ALARM_SEVERITY_SCORE)
from llm_insights import (
    generate_insight_llm,
    generate_insight_local,
    generate_text_llm,
    get_llm_provider_status,
    RCA_RECOMMENDATIONS,
)
from agent_orchestrator import TelecomAgentOrchestrator

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="5G RCA Analytics",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #0e1117; }
    .metric-card {
        background: linear-gradient(135deg, #1e2130, #262d40);
        border-radius: 12px;
        padding: 16px 20px;
        border: 1px solid #2d3450;
        box-shadow: 0 4px 12px rgba(0,0,0,0.3);
    }
    .rca-badge {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 20px;
        font-size: 12px;
        font-weight: 600;
        margin: 2px;
    }
    .conf-high { background: #1a3a1a; color: #4caf50; border: 1px solid #4caf50; }
    .conf-med  { background: #3a2a00; color: #ff9800; border: 1px solid #ff9800; }
    .conf-low  { background: #3a1a1a; color: #f44336; border: 1px solid #f44336; }
    .section-header {
        font-size: 18px; font-weight: 700; color: #7eb6ff;
        border-bottom: 2px solid #2d3450; padding-bottom: 6px; margin-bottom: 12px;
    }
    .insight-box {
        background: #1a1f2e; border-radius: 8px; padding: 14px;
        border-left: 4px solid #7eb6ff; margin: 6px 0;
    }
    .rec-item { color: #a8d8a8; margin: 4px 0; padding-left: 8px; }
    .stSelectbox > div { background: #1e2130; }
</style>
""", unsafe_allow_html=True)

# ── Data loading ──────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    base = os.path.join(os.path.dirname(__file__), "data")
    kpi    = pd.read_excel(f"{base}/kpi.xlsx",        parse_dates=["timestamp"])
    alarms = pd.read_excel(f"{base}/alarms.xlsx",     parse_dates=["timestamp"])
    latlon = pd.read_excel(f"{base}/latlon.xlsx")
    params = pd.read_excel(f"{base}/parameters.xlsx", parse_dates=["timestamp"])
    for df in [kpi, alarms, params]:
        df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.normalize()
    return kpi, alarms, latlon, params

kpi_df, alarms_df, latlon_df, params_df = load_data()
all_dates = sorted(kpi_df["timestamp"].unique())
llm_status = get_llm_provider_status()


def add_timestamp_marker(fig, ts, line_dash="dash", line_color="red", annotation_text=None):
    fig.add_vline(x=ts, line_dash=line_dash, line_color=line_color)
    if annotation_text:
        fig.add_annotation(
            x=ts,
            y=1,
            xref="x",
            yref="paper",
            text=annotation_text,
            showarrow=False,
            yshift=10,
            font=dict(color=line_color),
            bgcolor="rgba(0,0,0,0.55)",
        )


def detect_parameter_changes(cell_params_df, param_cols, change_date=None):
    changes = []
    cell_params_df = cell_params_df.sort_values("timestamp").copy()
    if cell_params_df.empty:
        return pd.DataFrame()

    for col in param_cols:
        prev_series = cell_params_df[col].shift(1)
        changed_mask = prev_series.notna() & cell_params_df[col].ne(prev_series)
        if change_date is not None:
            changed_mask &= cell_params_df["timestamp"].eq(pd.Timestamp(change_date))
        changed_rows = cell_params_df.loc[changed_mask, ["timestamp", "cell_id", "Gnbid", col]].copy()

        for row_idx, row in changed_rows.iterrows():
            changes.append({
                "cell_id": row["cell_id"],
                "Gnbid": row["Gnbid"],
                "Parameter": col,
                "Changed On": row["timestamp"].strftime("%Y-%m-%d"),
                "Old Value": prev_series.loc[row_idx],
                "New Value": row[col],
            })

    return pd.DataFrame(changes)


def is_kpi_deviated_value(kpi_name, value):
    cfg = KPI_THRESHOLDS.get(kpi_name)
    if cfg is None or pd.isna(value):
        return False
    if cfg["dir"] == "high" and cfg["high"] is not None:
        return value > cfg["high"]
    if cfg["dir"] == "low" and cfg["low"] is not None:
        return value < cfg["low"]
    return False


def get_cell_kpi_value(act_kpi_lookup, cell_id, kpi_name):
    if cell_id not in act_kpi_lookup.index or kpi_name not in act_kpi_lookup.columns:
        return None
    value = act_kpi_lookup.loc[cell_id, kpi_name]
    if isinstance(value, pd.Series):
        return value.iloc[0]
    return value


def format_provider_label(provider_name):
    mapping = {
        "groq": "Groq",
        "anthropic": "Anthropic",
        "local": "Local Fallback",
    }
    return mapping.get(provider_name, str(provider_name).title())


def build_classic_chatbot_answer(query, kpi_df, alarms_df, latlon_df, params_df, offenders_df, rca_results, act_ts):
    context_parts = []
    q_lower = query.lower()
    act_kpi = kpi_df[kpi_df["timestamp"] == act_ts]
    today_alm = alarms_df[alarms_df["timestamp"] == act_ts]

    if any(w in q_lower for w in ["worst", "top", "bottom", "lowest", "highest"]):
        if "throughput" in q_lower or "thp" in q_lower:
            data = act_kpi.nsmallest(5, "userthpDL")[["cell_id", "Gnbid", "userthpDL", "userthpUL", "prb_utilization"]].to_string(index=False)
            context_parts.append(f"Top 5 worst cells by DL throughput on {act_ts.date()}:\n{data}")
        elif "prb" in q_lower:
            data = act_kpi.nlargest(5, "prb_utilization")[["cell_id", "prb_utilization", "avgRRCuser"]].to_string(index=False)
            context_parts.append(f"Top 5 cells by PRB utilization:\n{data}")
        elif "availability" in q_lower:
            data = act_kpi.nsmallest(5, "availability")[["cell_id", "availability"]].to_string(index=False)
            context_parts.append(f"Top 5 cells by lowest availability:\n{data}")
        elif "alarm" in q_lower:
            data = today_alm.groupby("cell_id").size().nlargest(5).to_string()
            context_parts.append(f"Top 5 cells by alarm count today:\n{data}")

    if "critical" in q_lower and "alarm" in q_lower:
        crit = today_alm[today_alm["severity"] == "Critical"][["cell_id", "alarm_name", "status"]]
        context_parts.append(f"Critical alarms today:\n{crit.to_string(index=False) if not crit.empty else 'None'}")

    if "availability" in q_lower and "below" in q_lower:
        low_av = act_kpi[act_kpi["availability"] < 95][["cell_id", "availability"]]
        context_parts.append(f"Cells with availability below 95%:\n{low_av.to_string(index=False) if not low_av.empty else 'None found'}")

    if "rca" in q_lower and "frequent" in q_lower and rca_results:
        rca_cnt = pd.Series([r["rca"] for r in rca_results]).value_counts().to_string()
        context_parts.append(f"RCA frequency distribution:\n{rca_cnt}")

    if "average" in q_lower or "avg" in q_lower:
        if "prb" in q_lower:
            context_parts.append(f"Average PRB utilization today: {act_kpi['prb_utilization'].mean():.2f}%")
        elif "throughput" in q_lower or "thp" in q_lower:
            context_parts.append(f"Average DL throughput today: {act_kpi['userthpDL'].mean():.2f} Mbps")
        elif "availability" in q_lower:
            context_parts.append(f"Average availability today: {act_kpi['availability'].mean():.2f}%")

    if "gnb" in q_lower and ("offender" in q_lower or "worst" in q_lower) and not offenders_df.empty:
        gnb_off = offenders_df.groupby("Gnbid").size().sort_values(ascending=False).to_string()
        context_parts.append(f"Offenders per GNB:\n{gnb_off}")

    if "parameter" in q_lower and "change" in q_lower:
        param_changes = []
        param_cols_l = ["ssbpowerboost", "A2_Critical", "loadBalancing", "Antenna RET tilt", "cell range"]
        for cell in params_df["cell_id"].unique():
            cp = params_df[params_df["cell_id"] == cell].sort_values("timestamp")
            for col in param_cols_l:
                diffs = cp[col].diff().fillna(0)
                if (diffs != 0).any():
                    param_changes.append(f"{cell}: {col} changed")
        context_parts.append("Parameter changes detected:\n" + "\n".join(param_changes[:20]))

    if "compare" in q_lower or "vs" in q_lower or "neighbor" in q_lower:
        cells_mentioned = [c for c in kpi_df["cell_id"].unique() if c.upper() in query.upper()]
        if cells_mentioned:
            sc = cells_mentioned[0]
            nbrs = get_neighbors(sc, latlon_df, 3)
            nbr_data = act_kpi[act_kpi["cell_id"].isin([sc] + nbrs)][
                ["cell_id", "prb_utilization", "userthpDL", "availability", "cqi"]
            ].to_string(index=False)
            context_parts.append(f"Comparison of {sc} vs neighbors:\n{nbr_data}")

    context = "\n\n".join(context_parts) if context_parts else f"""
Dataset summary for {act_ts.date()}:
- Total cells: {kpi_df['cell_id'].nunique()}
- Offender cells: {len(offenders_df)}
- Alarms today: {len(today_alm)}
- Avg PRB: {act_kpi['prb_utilization'].mean():.1f}%
- Avg DL Thp: {act_kpi['userthpDL'].mean():.1f} Mbps
- Avg Availability: {act_kpi['availability'].mean():.2f}%
"""

    prompt = f"""You are a 5G telecom data analyst. Answer the question using ONLY the data context below.
Be precise with numbers. Use bullet points when listing items. Keep it concise but complete.

DATA CONTEXT:
{context}

USER QUESTION: {query}

Answer:"""

    try:
        answer, provider = generate_text_llm(prompt, max_tokens=1000)
        if not answer:
            raise Exception("No remote LLM provider configured")
    except Exception:
        provider = "local"
        if context_parts:
            answer = "**Based on the data:**\n\n" + "\n\n".join(context_parts)
        else:
            answer = f"I found the following for **{act_ts.date()}**:\n\n{context}"

    return {
        "answer": answer,
        "provider": provider,
    }

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📡 5G RCA Analytics")
    st.markdown("---")
    page = st.radio("Navigation", [
        "🏠 Overall Dashboard",
        "🔍 Offender Analysis",
        "🧠 RCA Dashboard",
        "🚨 Alarm Dashboard",
        "⚙️ Parameter Dashboard",
        "💬 RAG Chatbot",
    ])
    st.markdown("---")
    activity_date = st.selectbox(
        "📅 Activity Date",
        options=all_dates,
        index=len(all_dates)-1,
        format_func=lambda d: pd.Timestamp(d).strftime("%Y-%m-%d")
    )
    act_ts = pd.Timestamp(activity_date)
    lookback = st.slider("Lookback Days", 7, 14, 7)
    st.markdown("---")
    use_llm = st.toggle("🤖 Use LLM Insights", value=False,
                         help="Prefer Groq when GROQ_API_KEY is set, then Anthropic when ANTHROPIC_API_KEY is set, otherwise use local logic.")
    agent_mode = st.toggle("Agent Mode", value=False,
                           help="Enable orchestrated routing that decides which analysis modules to run per query.")
    st.caption(f"LLM backend: {llm_status['preferred_provider']}")
    st.markdown(f"**Data:** {kpi_df['cell_id'].nunique()} cells | {kpi_df['Gnbid'].nunique()} gNBs")
    st.markdown(f"**Date range:** {pd.Timestamp(all_dates[0]).strftime('%d %b')} – {pd.Timestamp(all_dates[-1]).strftime('%d %b %Y')}")

# ── Session state for RCA cache ───────────────────────────────────────────────
cache_key = f"{activity_date}_{lookback}"
if "rca_cache" not in st.session_state or st.session_state.get("rca_key") != cache_key:
    with st.spinner("Running RCA engine..."):
        offenders_df, rca_results = build_rca_report(kpi_df, alarms_df, params_df, latlon_df, activity_date, lookback)
    st.session_state["rca_cache"]  = (offenders_df, rca_results)
    st.session_state["rca_key"]    = cache_key

offenders_df, rca_results = st.session_state["rca_cache"]

# ─────────────────────────────────────────────────────────────────────────────
# PAGE 1: OVERALL DASHBOARD
# ─────────────────────────────────────────────────────────────────────────────
if page == "🏠 Overall Dashboard":
    st.markdown(f"## 📡 5G Network – Overall Dashboard")
    st.markdown(f"**Activity Date:** {act_ts.strftime('%A, %d %B %Y')}  |  Lookback: {lookback} days")

    act_kpi = kpi_df[kpi_df["timestamp"] == act_ts]
    total_cells    = kpi_df["cell_id"].nunique()
    offender_count = len(offenders_df)
    act_alarms_day = alarms_df[alarms_df["timestamp"] == act_ts]
    critical_alarms = len(act_alarms_day[act_alarms_day["severity"] == "Critical"])

    avg_avail = act_kpi["availability"].mean() if not act_kpi.empty else 0
    avg_prb   = act_kpi["prb_utilization"].mean() if not act_kpi.empty else 0
    avg_thp   = act_kpi["userthpDL"].mean() if not act_kpi.empty else 0

    # KPI cards
    c1,c2,c3,c4,c5,c6 = st.columns(6)
    with c1: st.metric("Total Cells",     total_cells)
    with c2: st.metric("Offenders",       offender_count,    delta=f"{offender_count/total_cells*100:.0f}% of cells", delta_color="inverse")
    with c3: st.metric("Avg Availability",f"{avg_avail:.1f}%")
    with c4: st.metric("Avg PRB Util",    f"{avg_prb:.1f}%")
    with c5: st.metric("Avg DL Thp (Mbps)",f"{avg_thp:.1f}")
    with c6: st.metric("Critical Alarms", critical_alarms, delta_color="inverse")

    st.markdown("---")
    col_l, col_r = st.columns([1.4, 1])

    with col_l:
        # Top degraded cells bar
        st.markdown('<div class="section-header">Top Degraded Cells (# KPIs Deviated)</div>', unsafe_allow_html=True)
        if not offenders_df.empty:
            top_off = offenders_df.nlargest(10, "n_deviated")
            rca_map = {r["cell_id"]: r["rca"] for r in rca_results}
            top_off = top_off.copy()
            top_off["rca"] = top_off["cell_id"].map(rca_map).fillna("Unknown")
            fig = px.bar(top_off, x="cell_id", y="n_deviated", color="rca",
                         labels={"n_deviated":"KPIs Deviated","cell_id":"Cell"},
                         color_discrete_sequence=px.colors.qualitative.Bold)
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                              font_color="white", height=300, margin=dict(t=10,b=10))
            st.plotly_chart(fig, use_container_width=True)

    with col_r:
        st.markdown('<div class="section-header">RCA Distribution</div>', unsafe_allow_html=True)
        if rca_results:
            rca_counts = pd.Series([r["rca"] for r in rca_results]).value_counts()
            fig2 = px.pie(values=rca_counts.values, names=rca_counts.index,
                          hole=0.45, color_discrete_sequence=px.colors.qualitative.Bold)
            fig2.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="white",
                               height=300, margin=dict(t=10,b=10))
            st.plotly_chart(fig2, use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        st.markdown('<div class="section-header">Alarm Severity Distribution (Today)</div>', unsafe_allow_html=True)
        if not act_alarms_day.empty:
            sev_counts = act_alarms_day["severity"].value_counts()
            colors = {"Critical":"#f44336","Major":"#ff9800","Warning":"#ffeb3b","Minor":"#8bc34a"}
            fig3 = px.bar(x=sev_counts.index, y=sev_counts.values,
                          color=sev_counts.index,
                          color_discrete_map=colors,
                          labels={"x":"Severity","y":"Count"})
            fig3.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                               font_color="white", height=260, margin=dict(t=10,b=10), showlegend=False)
            st.plotly_chart(fig3, use_container_width=True)

    with col4:
        st.markdown('<div class="section-header">Network KPI Trend (All Cells Avg)</div>', unsafe_allow_html=True)
        daily_avg = kpi_df.groupby("timestamp")["prb_utilization"].mean().reset_index()
        daily_thp = kpi_df.groupby("timestamp")["userthpDL"].mean().reset_index()
        fig4 = make_subplots(specs=[[{"secondary_y": True}]])
        fig4.add_trace(go.Scatter(x=daily_avg["timestamp"], y=daily_avg["prb_utilization"],
                                   name="PRB Util %", line=dict(color="#7eb6ff")), secondary_y=False)
        fig4.add_trace(go.Scatter(x=daily_thp["timestamp"], y=daily_thp["userthpDL"],
                                   name="DL Thp Mbps", line=dict(color="#4caf50")), secondary_y=True)
        add_timestamp_marker(fig4, act_ts, line_dash="dash", line_color="red",
                             annotation_text="Activity Date")
        fig4.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                           font_color="white", height=260, margin=dict(t=10,b=10))
        st.plotly_chart(fig4, use_container_width=True)

    # Cluster health
    st.markdown("---")
    st.markdown('<div class="section-header">GNB Cluster Health</div>', unsafe_allow_html=True)
    gnb_stats = []
    for gnb in kpi_df["Gnbid"].unique():
        gnb_cells = kpi_df[kpi_df["Gnbid"]==gnb]["cell_id"].unique()
        gnb_off   = sum(1 for c in gnb_cells if c in (offenders_df["cell_id"].values if not offenders_df.empty else []))
        gnb_stats.append({"GNB": gnb, "Total Cells": len(gnb_cells),
                          "Offenders": gnb_off,
                          "Health Score (%)": round((1 - gnb_off/len(gnb_cells))*100,1)})
    gnb_df = pd.DataFrame(gnb_stats)
    st.dataframe(gnb_df.style.background_gradient(subset=["Health Score (%)"], cmap="RdYlGn"),
                 use_container_width=True, hide_index=True)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE 2: OFFENDER DASHBOARD
# ─────────────────────────────────────────────────────────────────────────────
elif page == "🔍 Offender Analysis":
    st.markdown("## 🔍 Offender Cell Analysis")
    if offenders_df.empty:
        st.success("✅ No offender cells detected on this date.")
    else:
        top_off = offenders_df.nlargest(10, "n_deviated")
        rca_map = {r["cell_id"]: r["rca"] for r in rca_results}

        selected_cell = st.selectbox("Select Offender Cell",
                                     options=top_off["cell_id"].tolist(),
                                     format_func=lambda c: f"{c} ({rca_map.get(c,'?')}) — {top_off[top_off['cell_id']==c]['n_deviated'].values[0]} KPIs deviated")

        cell_data = offenders_df[offenders_df["cell_id"] == selected_cell].iloc[0]
        cell_rca  = next((r for r in rca_results if r["cell_id"]==selected_cell), {})

        col1, col2 = st.columns([1, 2])
        with col1:
            st.markdown("### 📊 Deviated KPIs")
            dev_df = pd.DataFrame(cell_data["deviated_kpis"])
            if not dev_df.empty:
                st.dataframe(dev_df[["kpi","value","threshold","baseline","deviation_pct"]]
                             .style.map(lambda v: "color: #f44336" if isinstance(v, (int, float, np.number)) and v > 20 else "",
                                        subset=["deviation_pct"]),
                             use_container_width=True, hide_index=True)

        with col2:
            st.markdown("### 📈 KPI Trend (7-day + Activity Date)")
            kpi_sel = st.selectbox("KPI to plot", options=[d["kpi"] for d in cell_data["deviated_kpis"]])
            pre_start = act_ts - pd.Timedelta(days=lookback)
            trend_df  = kpi_df[(kpi_df["cell_id"]==selected_cell) &
                                (kpi_df["timestamp"] >= pre_start)].sort_values("timestamp")
            if not trend_df.empty and kpi_sel in trend_df.columns:
                threshold = KPI_THRESHOLDS[kpi_sel].get("high") or KPI_THRESHOLDS[kpi_sel].get("low")
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=trend_df["timestamp"], y=trend_df[kpi_sel],
                                         mode="lines+markers", name=kpi_sel, line=dict(color="#7eb6ff", width=2)))
                if threshold:
                    fig.add_hline(y=threshold, line_dash="dash", line_color="#f44336",
                                  annotation_text=f"Threshold: {threshold}")
                add_timestamp_marker(fig, act_ts, line_dash="dot", line_color="orange",
                                     annotation_text="Activity Date")
                fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                                  font_color="white", height=280, margin=dict(t=20,b=10))
                st.plotly_chart(fig, use_container_width=True)

        # Neighbor comparison
        st.markdown("### 🗺️ Neighbor Comparison")
        neighbors = get_neighbors(selected_cell, latlon_df, n=5)
        cluster_cells = kpi_df[
            (kpi_df["Gnbid"] == cell_data["Gnbid"]) & (kpi_df["timestamp"] == act_ts)
        ]["cell_id"].dropna().unique().tolist()
        cluster_peer_cells = [c for c in cluster_cells if c != selected_cell]
        act_kpi_lookup = kpi_df[kpi_df["timestamp"] == act_ts].set_index("cell_id")
        thr_cfg = KPI_THRESHOLDS.get(kpi_sel, {})
        threshold = thr_cfg.get("high") if thr_cfg.get("dir") == "high" else thr_cfg.get("low")
        direction_label = "above" if thr_cfg.get("dir") == "high" else "below"

        neighbor_deviated = []
        for nbr in neighbors:
            nbr_val = get_cell_kpi_value(act_kpi_lookup, nbr, kpi_sel)
            if is_kpi_deviated_value(kpi_sel, nbr_val):
                neighbor_deviated.append(f"{nbr} ({nbr_val:.2f})")

        cluster_deviated = []
        for cluster_cell in cluster_peer_cells:
            cluster_val = get_cell_kpi_value(act_kpi_lookup, cluster_cell, kpi_sel)
            if is_kpi_deviated_value(kpi_sel, cluster_val):
                cluster_deviated.append(f"{cluster_cell} ({cluster_val:.2f})")

        st.markdown("### KPI Deviation Presence")
        kc1, kc2 = st.columns(2)
        with kc1:
            st.metric("Top 5 Neighbors With Same Deviation", f"{len(neighbor_deviated)} / {len(neighbors)}")
            if neighbor_deviated:
                st.warning(
                    f"For `{selected_cell}`, the selected KPI `{kpi_sel}` is also deviated in top 5 neighbors "
                    f"on {act_ts.strftime('%Y-%m-%d')} ({direction_label} threshold {threshold}): "
                    + ", ".join(neighbor_deviated)
                )
            else:
                st.success(
                    f"For `{selected_cell}`, the selected KPI `{kpi_sel}` is not deviated in the top 5 neighbors "
                    f"on {act_ts.strftime('%Y-%m-%d')}."
                )
        with kc2:
            st.metric("Cluster Peers With Same Deviation", f"{len(cluster_deviated)} / {len(cluster_peer_cells)}")
            if cluster_deviated:
                st.warning(
                    f"For `{selected_cell}`, the selected KPI `{kpi_sel}` is also deviated in the same GNB cluster "
                    f"on {act_ts.strftime('%Y-%m-%d')} ({direction_label} threshold {threshold}): "
                    + ", ".join(cluster_deviated)
                )
            else:
                st.success(
                    f"For `{selected_cell}`, the selected KPI `{kpi_sel}` is not deviated in the rest of the GNB cluster "
                    f"on {act_ts.strftime('%Y-%m-%d')}."
                )
        if neighbors:
            nbr_kpi = kpi_df[(kpi_df["cell_id"].isin([selected_cell]+neighbors)) &
                              (kpi_df["timestamp"] == act_ts)][["cell_id","prb_utilization","avgRRCuser","userthpDL","availability","cqi"]].copy()
            nbr_kpi["Type"] = nbr_kpi["cell_id"].apply(lambda c: "⭐ Selected" if c==selected_cell else "Neighbor")
            st.dataframe(nbr_kpi.set_index("cell_id"), use_container_width=True)

        # Alarm timeline
        st.markdown("### 🚨 Active Alarms on Activity Date")
        alm = cell_alarms(alarms_df, selected_cell, act_ts)
        if not alm.empty:
            st.dataframe(alm[["alarm_name","severity","status"]].reset_index(drop=True),
                         use_container_width=True, hide_index=True)
        else:
            st.info("No alarms on this date for the selected cell.")

        # Alarm trend
        cell_alm_hist = alarms_df[alarms_df["cell_id"]==selected_cell].groupby(
            ["timestamp","severity"]).size().reset_index(name="count")
        if not cell_alm_hist.empty:
            fig_alm = px.bar(cell_alm_hist, x="timestamp", y="count", color="severity",
                             color_discrete_map={"Critical":"#f44336","Major":"#ff9800","Warning":"#ffeb3b","Minor":"#8bc34a"},
                             title="Alarm History")
            fig_alm.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                                   font_color="white", height=250, margin=dict(t=30,b=10))
            st.plotly_chart(fig_alm, use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE 3: RCA DASHBOARD
# ─────────────────────────────────────────────────────────────────────────────
elif page == "🧠 RCA Dashboard":
    st.markdown("## 🧠 Root Cause Analysis Dashboard")
    if not rca_results:
        st.success("✅ No RCA findings for this date.")
    else:
        rca_df = pd.DataFrame([{
            "Cell": r["cell_id"], "GNB": r["Gnbid"], "RCA": r["rca"],
            "Confidence": r["confidence"], "# KPIs Deviated": r["n_deviated"],
            "# Alarms": len(r["alarms"])
        } for r in rca_results]).sort_values("Confidence", ascending=False)

        col1, col2 = st.columns([2, 1])
        with col1:
            st.markdown("### 📋 All RCA Results")
            def conf_color(val):
                if val >= 0.7: return "color: #4caf50"
                elif val >= 0.5: return "color: #ff9800"
                return "color: #f44336"
            st.dataframe(rca_df.style.map(conf_color, subset=["Confidence"]),
                         use_container_width=True, hide_index=True)

        with col2:
            st.markdown("### RCA Breakdown")
            rca_gb = rca_df.groupby("RCA").size().reset_index(name="Count")
            fig = px.pie(rca_gb, values="Count", names="RCA", hole=0.4,
                         color_discrete_sequence=px.colors.qualitative.Bold)
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="white",
                               height=280, margin=dict(t=10,b=10))
            st.plotly_chart(fig, use_container_width=True)

        st.markdown("---")
        st.markdown("### 🔬 Detailed Cell RCA Insight")
        sel_cell = st.selectbox("Select cell for detailed insight",
                                [r["cell_id"] for r in rca_results])
        cell_res = next((r for r in rca_results if r["cell_id"]==sel_cell), None)
        if cell_res:
            with st.spinner("Generating insights..."):
                if use_llm:
                    insight = generate_insight_llm(cell_res, params_df, act_ts)
                else:
                    insight = generate_insight_local(cell_res, params_df, act_ts)

            sev_color = {"Mild":"#4caf50","Moderate":"#ff9800","Severe":"#f44336"}.get(insight.get("severity",""), "#7eb6ff")
            conf_val  = insight["confidence"]
            conf_class= "conf-high" if conf_val>=0.7 else "conf-med" if conf_val>=0.5 else "conf-low"
            provider_label = format_provider_label(insight.get("llm_provider", "local"))

            st.markdown(f"""
            <div class="metric-card">
                <h3 style="margin:0;color:#7eb6ff">{sel_cell}</h3>
                <span class="rca-badge {conf_class}">RCA: {insight['rca']}</span>
                <span class="rca-badge" style="background:#1a2040;color:{sev_color};border:1px solid {sev_color}">
                    Severity: {insight.get('severity','N/A')}
                </span>
                <span class="rca-badge conf-{'high' if conf_val>=0.7 else 'med' if conf_val>=0.5 else 'low'}">
                    Confidence: {int(conf_val*100)}%
                </span>
                <span class="rca-badge" style="background:#1d2436;color:#d6e4ff;border:1px solid #5b6b92">
                    Provider: {provider_label}
                </span>
            </div>
            """, unsafe_allow_html=True)

            c1, c2 = st.columns(2)
            with c1:
                st.markdown('<div class="insight-box">', unsafe_allow_html=True)
                st.markdown("**📌 Basic Observation**")
                st.write(insight.get("basic_observation",""))
                st.markdown("</div>", unsafe_allow_html=True)

                st.markdown('<div class="insight-box">', unsafe_allow_html=True)
                st.markdown("**🔍 Root Cause Explanation**")
                st.write(insight.get("root_cause_explanation",""))
                st.markdown("</div>", unsafe_allow_html=True)

            with c2:
                st.markdown('<div class="insight-box">', unsafe_allow_html=True)
                st.markdown("**📢 Impact Analysis**")
                st.write(insight.get("impact_analysis",""))
                st.markdown("</div>", unsafe_allow_html=True)

                st.markdown('<div class="insight-box">', unsafe_allow_html=True)
                st.markdown("**✅ Recommendations**")
                recs = insight.get("recommendations", [])
                for i, r in enumerate(recs, 1):
                    st.markdown(f'<div class="rec-item">🔹 {r}</div>', unsafe_allow_html=True)
                st.markdown(f"\n**🛡️ Preventive:** {insight.get('preventive','')}")
                st.markdown("</div>", unsafe_allow_html=True)

            # All RCA scores
            if cell_res.get("all_scores"):
                st.markdown("**📊 All RCA Scores**")
                scores_df = pd.DataFrame(cell_res["all_scores"], columns=["RCA Class","Score"])
                fig_sc = px.bar(scores_df, x="Score", y="RCA Class", orientation="h",
                                color="Score", color_continuous_scale="Blues")
                fig_sc.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                                     font_color="white", height=220, margin=dict(t=10,b=10))
                st.plotly_chart(fig_sc, use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE 4: ALARM DASHBOARD
# ─────────────────────────────────────────────────────────────────────────────
elif page == "🚨 Alarm Dashboard":
    st.markdown("## 🚨 Alarm Dashboard")

    col1, col2, col3, col4 = st.columns(4)
    with col1: st.metric("Total Alarms (All Time)", len(alarms_df))
    with col2: st.metric("Alarms Today", len(alarms_df[alarms_df["timestamp"]==act_ts]))
    with col3: st.metric("Critical Today",
                         len(alarms_df[(alarms_df["timestamp"]==act_ts) & (alarms_df["severity"]=="Critical")]))
    with col4: st.metric("Active (Not Cleared)",
                         len(alarms_df[(alarms_df["timestamp"]==act_ts) & (alarms_df["status"]!="Cleared")]))

    st.markdown("---")
    col_l, col_r = st.columns(2)
    with col_l:
        st.markdown("### Alarm Type Distribution")
        alarm_type_cnt = alarms_df["alarm_name"].value_counts().head(15)
        fig = px.bar(x=alarm_type_cnt.values, y=alarm_type_cnt.index, orientation="h",
                     color=alarm_type_cnt.values, color_continuous_scale="Reds",
                     labels={"x":"Count","y":"Alarm"})
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                          font_color="white", height=420, margin=dict(t=10,b=10))
        st.plotly_chart(fig, use_container_width=True)

    with col_r:
        st.markdown("### Alarm Severity Over Time")
        daily_alm = alarms_df.groupby(["timestamp","severity"]).size().reset_index(name="count")
        fig2 = px.area(daily_alm, x="timestamp", y="count", color="severity",
                       color_discrete_map={"Critical":"#f44336","Major":"#ff9800",
                                           "Warning":"#ffeb3b","Minor":"#8bc34a"})
        fig2.add_vline(x=act_ts, line_dash="dash", line_color="white")
        fig2.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                           font_color="white", height=420, margin=dict(t=10,b=10))
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("### 🔗 Alarm vs KPI Correlation")
    kpi_for_corr = ["prb_utilization","userthpDL","availability","drbdroprate","cqi"]
    merged = alarms_df.merge(kpi_df[["timestamp","cell_id"]+kpi_for_corr], on=["timestamp","cell_id"], how="left")
    alarm_kpi_avg = merged.groupby("alarm_name")[kpi_for_corr].mean().round(2)
    st.dataframe(alarm_kpi_avg, use_container_width=True)

    st.markdown("### 📋 Alarm Log (Today)")
    today_alarms = alarms_df[alarms_df["timestamp"]==act_ts].sort_values("severity")
    st.dataframe(today_alarms[["cell_id","Gnbid","alarm_name","severity","status"]].reset_index(drop=True),
                 use_container_width=True, hide_index=True)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE 5: PARAMETER DASHBOARD
# ─────────────────────────────────────────────────────────────────────────────
elif page == "⚙️ Parameter Dashboard":
    st.markdown("## Parameter Dashboard")

    param_cols = ["ssbpowerboost","A2_Critical","loadBalancing","Antenna RET tilt","cell range"]
    st.markdown("### Cell Selection")
    sel_cell_p = st.selectbox("Select Cell", options=sorted(params_df["cell_id"].unique()))
    sel_param  = st.selectbox("Select Parameter", options=param_cols)
    cell_p_trend = params_df[params_df["cell_id"]==sel_cell_p].sort_values("timestamp")

    # Detect changes
    changes_df = detect_parameter_changes(cell_p_trend, param_cols, change_date=act_ts)

    if not changes_df.empty:
        col1, col2 = st.columns([2, 1])
        with col1:
            st.markdown("### Parameter Changes On Activity Date")
            st.dataframe(changes_df.sort_values("Changed On", ascending=False),
                         use_container_width=True, hide_index=True)
        with col2:
            st.markdown(f"### Changes by Parameter: {sel_cell_p}")
            pc = changes_df["Parameter"].value_counts()
            fig = px.pie(values=pc.values, names=pc.index, hole=0.3,
                         color_discrete_sequence=px.colors.qualitative.Pastel)
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="white",
                               height=280, margin=dict(t=10,b=10))
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.info(f"No parameter changes detected on the activity date for {sel_cell_p}.")

    st.markdown("---")
    st.markdown("### Cell Parameter Trend")
    if not cell_p_trend.empty:
        fig_p = go.Figure()
        fig_p.add_trace(go.Scatter(x=cell_p_trend["timestamp"], y=cell_p_trend[sel_param],
                                   mode="lines+markers", name=sel_param,
                                   line=dict(color="#ff9800", width=2)))
        add_timestamp_marker(fig_p, act_ts, line_dash="dash", line_color="red",
                             annotation_text="Activity Date")
        fig_p.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                            font_color="white", height=280, margin=dict(t=20,b=10))
        st.plotly_chart(fig_p, use_container_width=True)

        st.markdown("**Current Parameter Snapshot**")
        snap = params_df[(params_df["cell_id"]==sel_cell_p) & (params_df["timestamp"]==act_ts)]
        if not snap.empty:
            st.dataframe(snap[param_cols].T.rename(columns={snap.index[0]:"Value"}),
                         use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE 6: RAG CHATBOT
# ─────────────────────────────────────────────────────────────────────────────
elif page == "💬 RAG Chatbot":
    st.markdown("## 💬 RAG Data Chatbot")
    st.markdown(
        "Agent Mode routes the query across RCA, neighbor, cluster, alarm, parameter, RAG, and LLM modules."
        if agent_mode else
        "Ask questions about the telecom dataset. The assistant uses your actual data to answer."
    )

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    # Display history
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # Quick queries
    with st.expander("💡 Example Queries"):
        ex_queries = [
            "Show top 5 worst cells by DL throughput today",
            "Which cells have critical alarms today?",
            "What is the average PRB utilization across all cells?",
            "Which RCA type is most frequent?",
            "Show cells with availability below 95%",
            "Compare CELL_001 KPIs vs its neighbors today",
            "Which GNB has the most offenders?",
            "List all parameter changes detected",
        ]
        cols = st.columns(2)
        for i, q in enumerate(ex_queries):
            if cols[i%2].button(q, key=f"eq_{i}"):
                st.session_state["pending_query"] = q

    query = st.chat_input("Ask about your network data...")
    if not query and "pending_query" in st.session_state:
        query = st.session_state.pop("pending_query")

    if query:
        st.session_state.chat_history.append({"role":"user","content":query})
        with st.chat_message("user"):
            st.markdown(query)

        with st.chat_message("assistant"):
            with st.spinner("Agent is planning and running analyses..." if agent_mode else "Analyzing data..."):
                if agent_mode:
                    orchestrator = TelecomAgentOrchestrator(
                        kpi_df=kpi_df,
                        alarms_df=alarms_df,
                        latlon_df=latlon_df,
                        params_df=params_df,
                        offenders_df=offenders_df,
                        rca_results=rca_results,
                        activity_date=act_ts,
                        lookback=lookback,
                        use_llm=use_llm,
                    )
                    agent_result = orchestrator.run(query)
                    answer = agent_result["answer"]
                    provider = agent_result.get("provider", "local")
                    st.caption(f"Provider: {format_provider_label(provider)}")
                    st.markdown(answer)
                    with st.expander("Agent Execution Trace", expanded=False):
                        st.markdown("**Why this route**")
                        for reason in agent_result["plan"]["reasons"]:
                            st.markdown(f"- {reason}")
                        st.markdown("**Planned analyses**")
                        for analysis_name in agent_result["plan"]["analyses"]:
                            st.markdown(f"- {analysis_name}")
                else:
                    classic_result = build_classic_chatbot_answer(
                        query=query,
                        kpi_df=kpi_df,
                        alarms_df=alarms_df,
                        latlon_df=latlon_df,
                        params_df=params_df,
                        offenders_df=offenders_df,
                        rca_results=rca_results,
                        act_ts=act_ts,
                    )
                    answer = classic_result["answer"]
                    provider = classic_result["provider"]
                    st.caption(f"Provider: {format_provider_label(provider)}")
                    st.markdown(answer)
                st.session_state.chat_history.append({"role":"assistant","content":answer})

