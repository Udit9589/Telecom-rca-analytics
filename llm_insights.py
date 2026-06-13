import requests
import json
import pandas as pd
import os
from env_loader import load_local_env

load_local_env()

ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL = os.environ.get("GROQ_MODEL", "llama-3.1-8b-instant")
ANTHROPIC_MODEL = os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-4-20250514")

RCA_RECOMMENDATIONS = {
    "Overloaded Cell": {
        "actions": [
            "Enable load balancing across neighboring cells (set loadBalancing = ALLOWED)",
            "Add additional carriers or activate carrier aggregation",
            "Implement traffic steering to offload users to less congested neighbors",
            "Review and optimize PRB scheduling algorithm",
            "Consider deploying small cells or DAS in high-density areas",
        ],
        "preventive": "Monitor PRB utilization daily. Set alert threshold at 65%. Review load distribution weekly.",
    },
    "Coverage Issue": {
        "actions": [
            "Increase antenna downtilt to improve coverage in dead zones",
            "Optimize SSB power boost settings",
            "Verify antenna VSWR and cable integrity",
            "Consider deploying repeaters or small cells for indoor coverage",
            "Review UE power headroom and adjust cell edge parameters",
        ],
        "preventive": "Track CQI distribution weekly. Monitor pathloss trends. Conduct drive tests quarterly.",
    },
    "Overshooting": {
        "actions": [
            "Reduce SSB power boost to limit cell coverage footprint",
            "Increase antenna downtilt (mechanical or electrical) to reduce overshoot",
            "Reduce cell range parameter to limit handover boundary",
            "Audit and optimize neighbor cell list",
            "Check Msg2/Msg1 ratio and tune RACH parameters",
        ],
        "preventive": "Monitor setup failure rates vs. neighbor distance. Check tilt settings after any antenna work.",
    },
    "Throughput Issue": {
        "actions": [
            "Investigate and improve CQI/MCS distribution",
            "Check for interference sources and optimize inter-cell coordination",
            "Review BLER thresholds and adjust link adaptation parameters",
            "Verify backhaul capacity is not the bottleneck",
            "Enable or optimize MIMO configuration",
        ],
        "preventive": "Track daily average throughput per user. Alert if DL throughput drops >20% from baseline.",
    },
    "Availability Issue": {
        "actions": [
            "Dispatch field engineer to investigate hardware alarms",
            "Check power supply, rectifiers, and battery backup status",
            "Verify NG interface connectivity to core network",
            "Review gNB software logs for fault root cause",
            "Plan preventive hardware maintenance",
        ],
        "preventive": "Set up 24x7 alarm monitoring. Schedule monthly preventive maintenance. Ensure UPS health.",
    },
    "Mobility Issue": {
        "actions": [
            "Review and optimize handover parameters (A3 offset, hysteresis, TTT)",
            "Audit neighbor cell relationships (NCR) for missing or incorrect entries",
            "Check X2/Xn interface availability for seamless handover",
            "Balance load between cells to reduce ping-pong handovers",
            "Verify timing and synchronization between cells",
        ],
        "preventive": "Monitor HO failure rates weekly. Flag cells with >8% failure rate for immediate review.",
    },
    "Retainability Issue": {
        "actions": [
            "Investigate DRB drop causes (RLF, signaling, transport)",
            "Check transmission quality and packet loss on backhaul",
            "Review RLC retransmission statistics",
            "Optimize DRB timer configurations",
            "Coordinate with core team on PDU session stability",
        ],
        "preventive": "Track DRB drop rate daily. Correlate with alarm trends. Alert at >3% threshold.",
    },
    "Unknown": {
        "actions": [
            "Conduct detailed drive test to identify root cause",
            "Collect detailed KPI and alarm logs for expert analysis",
            "Escalate to L2/L3 support team",
        ],
        "preventive": "Flag for manual review. Monitor all KPIs closely.",
    },
}

SEVERITY_LABELS = {
    1: "Mild",
    2: "Moderate",
    3: "Severe",
}


def get_llm_provider_status():
    groq_key = os.environ.get("GROQ_API_KEY")
    anthropic_key = os.environ.get("ANTHROPIC_API_KEY")
    return {
        "groq_available": bool(groq_key),
        "anthropic_available": bool(anthropic_key),
        "preferred_provider": "groq" if groq_key else "anthropic" if anthropic_key else "local",
    }


def generate_text_llm(prompt, system_prompt=None, max_tokens=1000):
    status = get_llm_provider_status()
    if status["groq_available"]:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        resp = requests.post(
            GROQ_URL,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {os.environ['GROQ_API_KEY']}",
            },
            json={
                "model": GROQ_MODEL,
                "messages": messages,
                "max_completion_tokens": max_tokens,
                "temperature": 0.2,
            },
            timeout=30,
        )
        if resp.status_code == 200:
            return resp.json()["choices"][0]["message"]["content"], "groq"
        raise RuntimeError(f"Groq API request failed with status {resp.status_code}: {resp.text}")

    if status["anthropic_available"]:
        content = prompt if not system_prompt else f"{system_prompt}\n\n{prompt}"
        resp = requests.post(
            ANTHROPIC_URL,
            headers={
                "Content-Type": "application/json",
                "x-api-key": os.environ["ANTHROPIC_API_KEY"],
                "anthropic-version": "2023-06-01",
            },
            json={
                "model": ANTHROPIC_MODEL,
                "max_tokens": max_tokens,
                "messages": [{"role": "user", "content": content}],
            },
            timeout=30,
        )
        if resp.status_code == 200:
            return resp.json()["content"][0]["text"], "anthropic"
        raise RuntimeError(f"Anthropic API request failed with status {resp.status_code}: {resp.text}")

    return None, "local"


def _severity(n_deviated):
    if n_deviated <= 2:
        return "Mild"
    elif n_deviated <= 5:
        return "Moderate"
    return "Severe"


def _rca_explanation(rca, deviated_kpis, alarms, params_info):
    kpi_names = [d["kpi"] for d in deviated_kpis]
    alarm_names = [a["alarm_name"] for a in alarms]
    lines = []
    if rca == "Overloaded Cell":
        lines.append(f"PRB utilization and RRC user count are elevated, indicating the cell is serving more traffic than capacity allows.")
    elif rca == "Coverage Issue":
        lines.append(f"High pathloss combined with low CQI/MCS values indicates UEs are operating at the cell edge with poor signal quality.")
    elif rca == "Overshooting":
        lines.append(f"Elevated setup failures (RRC/NG/DRB) suggest the cell is attracting UEs from excessive distances, causing access issues.")
    elif rca == "Throughput Issue":
        lines.append(f"Low DL/UL throughput per user is correlated with degraded CQI and high BLER, indicating poor radio link conditions.")
    elif rca == "Availability Issue":
        lines.append(f"Cell availability is below threshold and/or service-impacting alarms are active, suggesting the cell is not fully operational.")
    elif rca == "Mobility Issue":
        lines.append(f"High intra/inter frequency handover failure rates indicate UEs are failing to transition between cells reliably.")
    elif rca == "Retainability Issue":
        lines.append(f"Elevated DRB drop rate indicates active sessions are being lost, impacting user experience during active calls/data sessions.")
    if alarm_names:
        lines.append(f"Active alarms corroborate this: {', '.join(alarm_names[:4])}.")
    if params_info:
        lines.append(f"Parameter context: {params_info}.")
    return " ".join(lines)


def generate_insight_local(cell_result, params_df, activity_date):
    cell = cell_result["cell_id"]
    rca = cell_result["rca"]
    deviated = cell_result["deviated_kpis"]
    alarms = cell_result["alarms"]
    conf = cell_result["confidence"]

    p = params_df[(params_df["cell_id"] == cell) & (params_df["timestamp"] == activity_date)]
    params_info = ""
    if not p.empty:
        row = p.iloc[0]
        params_info = (f"SSB Power Boost={row['ssbpowerboost']}, "
                       f"Load Balancing={'Allowed' if row['loadBalancing'] else 'Not Allowed'}, "
                       f"Tilt={row['Antenna RET tilt']}°, Cell Range={row['cell range']}m")

    severity = _severity(len(deviated))
    kpi_summary = "; ".join([f"{d['kpi']}={d['value']} (threshold {d['threshold']}, dev {d['deviation_pct']}%)"
                              for d in deviated[:5]])
    explanation = _rca_explanation(rca, deviated, alarms, params_info)
    rec = RCA_RECOMMENDATIONS.get(rca, RCA_RECOMMENDATIONS["Unknown"])

    return {
        "cell_id": cell,
        "rca": rca,
        "confidence": conf,
        "severity": severity,
        "basic_observation": f"Cell {cell} shows {len(deviated)} KPI degradation(s) on the activity date. Severity: {severity}. Impacted KPIs: {kpi_summary}.",
        "root_cause_explanation": explanation,
        "impact_analysis": (f"Users on this cell may experience {'congestion and delays' if rca=='Overloaded Cell' else 'poor signal quality' if rca in ['Coverage Issue','Throughput Issue'] else 'call drops and retainability issues' if rca=='Retainability Issue' else 'handover failures and mobility gaps' if rca=='Mobility Issue' else 'service unavailability' if rca=='Availability Issue' else 'setup failures' if rca=='Overshooting' else 'degraded service'}. "
                           f"Active alarms: {len(alarms)}. Confidence: {int(conf*100)}%."),
        "recommendations": rec["actions"],
        "preventive": rec["preventive"],
    }


def generate_insight_llm(cell_result, params_df, activity_date):
    """Try Groq first, then Anthropic, then fall back to local logic."""
    cell = cell_result["cell_id"]
    rca = cell_result["rca"]
    deviated = cell_result["deviated_kpis"]
    alarms = cell_result["alarms"]

    p = params_df[(params_df["cell_id"] == cell) & (params_df["timestamp"] == pd.Timestamp(activity_date))]
    params_info = {}
    if not p.empty:
        params_info = p.iloc[0][["ssbpowerboost","loadBalancing","Antenna RET tilt","cell range"]].to_dict()

    prompt = f"""You are a 5G telecom RCA expert. Analyze the following cell degradation and provide structured insights.

Cell: {cell}
RCA Class: {rca}
Confidence: {cell_result['confidence']}
Deviated KPIs: {json.dumps(deviated, indent=2)}
Active Alarms: {[a['alarm_name'] for a in alarms]}
Parameters: {json.dumps(params_info)}

Provide:
1. Basic Observation (1-2 sentences, mention severity: mild/moderate/severe)
2. Root Cause Explanation (2-3 sentences correlating KPIs, alarms, parameters)
3. Impact Analysis (user and network impact)
4. Top 3 Recommendations (actionable telecom steps)
5. Preventive Suggestion (1 sentence)

Keep it technical and concise. Format as JSON with keys: basic_observation, root_cause_explanation, impact_analysis, recommendations (list), preventive."""

    try:
        text, provider = generate_text_llm(prompt, max_tokens=1000)
        if text:
            clean = text.strip().lstrip("```json").rstrip("```").strip()
            parsed = json.loads(clean)
            parsed["cell_id"] = cell
            parsed["rca"] = rca
            parsed["confidence"] = cell_result["confidence"]
            parsed["severity"] = parsed.get("severity", _severity(len(deviated)))
            parsed["llm_provider"] = provider
            return parsed
    except Exception:
        pass

    local_result = generate_insight_local(cell_result, params_df, pd.Timestamp(activity_date))
    local_result["llm_provider"] = "local"
    return local_result
