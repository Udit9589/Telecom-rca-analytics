import pandas as pd
import numpy as np
from scipy.spatial.distance import cdist

# ── KPI thresholds ────────────────────────────────────────────────────────────
KPI_THRESHOLDS = {
    "prb_utilization":              {"high": 70,  "low": None, "dir": "high"},
    "avgRRCuser":                   {"high": 120, "low": None, "dir": "high"},
    "cqi":                          {"high": None,"low": 7,    "dir": "low"},
    "mcs":                          {"high": None,"low": 10,   "dir": "low"},
    "bler":                         {"high": 15,  "low": None, "dir": "high"},
    "rrcsetupfailure":              {"high": 5,   "low": None, "dir": "high"},
    "ngsetupfailure":               {"high": 2,   "low": None, "dir": "high"},
    "drbsetupfailure":              {"high": 5,   "low": None, "dir": "high"},
    "drbdroprate":                  {"high": 5,   "low": None, "dir": "high"},
    "userthpDL":                    {"high": None,"low": 20,   "dir": "low"},
    "userthpUL":                    {"high": None,"low": 10,   "dir": "low"},
    "availability":                 {"high": None,"low": 95,   "dir": "low"},
    "intra freq HO failure rate":   {"high": 10,  "low": None, "dir": "high"},
    "inter freq HO failure rate":   {"high": 15,  "low": None, "dir": "high"},
    "Pathloss":                     {"high": 135, "low": None, "dir": "high"},
    "ue power headroom":            {"high": None,"low": 5,    "dir": "low"},
}

ALARM_SEVERITY_SCORE = {"Critical": 4, "Major": 3, "Warning": 2, "Minor": 1}

AVAILABILITY_ALARMS = {"Cell Down", "NR Cell Unavailable", "gNB Out of Service",
                        "Power Failure", "Battery Low", "Rectifier Failure",
                        "Board Failure", "RRU Failure", "NG Interface Down",
                        "AMF Unreachable", "PDU Session Failure", "Fan Failure",
                        "High Temperature"}

TRANSMISSION_ALARMS = {"Link Down", "Packet Loss High", "Latency High", "Sync Loss"}
CONGESTION_ALARMS   = {"High PRB Utilization", "Call Drop Rate High"}
COVERAGE_ALARMS     = {"Low RSSI", "VSWR High"}
MOBILITY_ALARMS     = {"Handover Failure High", "RRC Success Rate Low"}


def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlam = np.radians(lon2 - lon1)
    a = np.sin(dphi/2)**2 + np.cos(phi1)*np.cos(phi2)*np.sin(dlam/2)**2
    return R * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))


def get_neighbors(cell_id, latlon_df, n=5):
    row = latlon_df[latlon_df["Cell_Name"] == cell_id]
    if row.empty:
        return []
    lat, lon = row.iloc[0]["Latitude"], row.iloc[0]["Longitude"]
    others = latlon_df[latlon_df["Cell_Name"] != cell_id].copy()
    others["dist_km"] = others.apply(
        lambda r: haversine_km(lat, lon, r["Latitude"], r["Longitude"]), axis=1)
    return others.nsmallest(n, "dist_km")["Cell_Name"].tolist()


def detect_offenders(kpi_df, activity_date, lookback_days=7):
    act = pd.Timestamp(activity_date)
    pre_start = act - pd.Timedelta(days=lookback_days)
    pre_df = kpi_df[(kpi_df["timestamp"] >= pre_start) & (kpi_df["timestamp"] < act)]
    act_df  = kpi_df[kpi_df["timestamp"] == act].copy()
    if act_df.empty:
        return pd.DataFrame(), pre_df

    pre_avg = pre_df.groupby("cell_id")[list(KPI_THRESHOLDS.keys())].mean()
    offenders = []

    for _, row in act_df.iterrows():
        cell = row["cell_id"]
        deviated = []
        for kpi, cfg in KPI_THRESHOLDS.items():
            if kpi not in row:
                continue
            val = row[kpi]
            thr = cfg["high"] if cfg["dir"] == "high" else cfg["low"]
            if thr is None:
                continue
            is_bad = (val > thr) if cfg["dir"] == "high" else (val < thr)
            if is_bad:
                base = pre_avg.loc[cell, kpi] if cell in pre_avg.index else np.nan
                dev_pct = ((val - base) / base * 100) if (pd.notna(base) and base != 0) else 0
                deviated.append({"kpi": kpi, "value": round(val, 2),
                                  "threshold": thr, "baseline": round(base, 2) if pd.notna(base) else None,
                                  "deviation_pct": round(dev_pct, 1)})
        if deviated:
            offenders.append({"cell_id": cell, "Gnbid": row["Gnbid"],
                               "deviated_kpis": deviated, "n_deviated": len(deviated)})
    return pd.DataFrame(offenders), pre_df


def cell_alarms(alarms_df, cell_id, date):
    dt = pd.Timestamp(date)
    return alarms_df[(alarms_df["cell_id"] == cell_id) & (alarms_df["timestamp"] == dt)]


def classify_rca(cell_row, alarms_df, params_df, latlon_df, kpi_df, act_date, offender_cells):
    cell = cell_row["cell_id"]
    deviated = {d["kpi"]: d["value"] for d in cell_row["deviated_kpis"]}
    alm = cell_alarms(alarms_df, cell, act_date)
    alarm_names = set(alm["alarm_name"].tolist())

    # Parameter snapshot for that date
    p = params_df[(params_df["cell_id"] == cell) & (params_df["timestamp"] == pd.Timestamp(act_date))]
    ssb     = p["ssbpowerboost"].values[0]  if not p.empty else 0
    lb      = p["loadBalancing"].values[0]  if not p.empty else 0
    tilt    = p["Antenna RET tilt"].values[0] if not p.empty else 0
    cr      = p["cell range"].values[0]     if not p.empty else 1000

    # Neighbor degradation
    neighbors = get_neighbors(cell, latlon_df, n=5)
    nbr_degraded = sum(1 for n in neighbors if n in offender_cells)
    nbr_ratio    = nbr_degraded / len(neighbors) if neighbors else 0

    # GNB cluster impact
    gnb     = cell_row["Gnbid"]
    gnb_cells = kpi_df[kpi_df["Gnbid"] == gnb]["cell_id"].nunique()
    gnb_off   = sum(1 for c in offender_cells
                    if not kpi_df[(kpi_df["cell_id"]==c) & (kpi_df["Gnbid"]==gnb)].empty)
    cluster_score = gnb_off / gnb_cells if gnb_cells else 0

    # ── Rule Engine ────────────────────────────────────────────────────────────
    scores = {}

    # Availability
    avail_alarm = bool(alarm_names & AVAILABILITY_ALARMS)
    if "availability" in deviated or avail_alarm:
        s = 0
        if "availability" in deviated:           s += 0.4
        if avail_alarm:                          s += 0.4
        if alarm_names & {"Cell Down","gNB Out of Service","Power Failure"}: s += 0.2
        scores["Availability Issue"] = min(s, 1.0)

    # Overloaded
    if "prb_utilization" in deviated or "avgRRCuser" in deviated:
        s = 0
        if "prb_utilization" in deviated:        s += 0.35
        if "avgRRCuser" in deviated:             s += 0.25
        if ssb > 3:                              s += 0.1
        if lb == 0:                              s += 0.1
        if nbr_ratio > 0.5:                      s += 0.1
        if CONGESTION_ALARMS & alarm_names:      s += 0.1
        scores["Overloaded Cell"] = min(s, 1.0)

    # Coverage
    if "Pathloss" in deviated or "cqi" in deviated or "mcs" in deviated:
        s = 0
        if "Pathloss" in deviated:               s += 0.3
        if "cqi" in deviated:                    s += 0.2
        if "mcs" in deviated:                    s += 0.15
        if "bler" in deviated:                   s += 0.1
        if "ue power headroom" in deviated:      s += 0.1
        if COVERAGE_ALARMS & alarm_names:        s += 0.1
        if nbr_ratio < 0.3:                      s += 0.05
        scores["Coverage Issue"] = min(s, 1.0)

    # Overshooting
    if any(k in deviated for k in ["rrcsetupfailure","ngsetupfailure","drbsetupfailure"]):
        s = 0
        if "rrcsetupfailure" in deviated:        s += 0.25
        if "ngsetupfailure" in deviated:         s += 0.2
        if "drbsetupfailure" in deviated:        s += 0.2
        if ssb > 3:                              s += 0.1
        if cr > 2000:                            s += 0.1
        if tilt < 4:                             s += 0.1
        scores["Overshooting"] = min(s, 1.0)

    # Throughput
    if "userthpDL" in deviated or "userthpUL" in deviated:
        s = 0
        if "userthpDL" in deviated:              s += 0.3
        if "userthpUL" in deviated:              s += 0.2
        if "cqi" in deviated:                    s += 0.2
        if "mcs" in deviated:                    s += 0.15
        if "bler" in deviated:                   s += 0.15
        scores["Throughput Issue"] = min(s, 1.0)

    # Mobility
    if "intra freq HO failure rate" in deviated or "inter freq HO failure rate" in deviated:
        s = 0
        if "intra freq HO failure rate" in deviated: s += 0.4
        if "inter freq HO failure rate" in deviated: s += 0.4
        if MOBILITY_ALARMS & alarm_names:            s += 0.2
        scores["Mobility Issue"] = min(s, 1.0)

    # Retainability
    if "drbdroprate" in deviated:
        s = 0.5
        if TRANSMISSION_ALARMS & alarm_names:    s += 0.3
        if "userthpDL" in deviated:              s += 0.1
        if cluster_score > 0.5:                  s += 0.1
        scores["Retainability Issue"] = min(s, 1.0)

    if not scores:
        return "Unknown", 0.3, []

    rca = max(scores, key=scores.get)
    conf = scores[rca]

    # ML tiebreak: if top-2 within 0.1, use feature-weighted approach
    sorted_scores = sorted(scores.items(), key=lambda x: -x[1])
    if len(sorted_scores) > 1 and (sorted_scores[0][1] - sorted_scores[1][1]) < 0.08:
        conf = sorted_scores[0][1] * 0.85  # reduce confidence for ambiguous

    return rca, round(conf, 2), sorted_scores


def build_rca_report(kpi_df, alarms_df, params_df, latlon_df, activity_date, lookback=7):
    offenders_df, pre_df = detect_offenders(kpi_df, activity_date, lookback)
    if offenders_df.empty:
        return offenders_df, []

    offender_cells = set(offenders_df["cell_id"].tolist())
    results = []
    for _, row in offenders_df.iterrows():
        rca, conf, all_scores = classify_rca(
            row, alarms_df, params_df, latlon_df, kpi_df, activity_date, offender_cells)
        alm = cell_alarms(alarms_df, row["cell_id"], activity_date)
        results.append({
            "cell_id":       row["cell_id"],
            "Gnbid":         row["Gnbid"],
            "rca":           rca,
            "confidence":    conf,
            "all_scores":    all_scores,
            "deviated_kpis": row["deviated_kpis"],
            "n_deviated":    row["n_deviated"],
            "alarms":        alm.to_dict("records"),
        })
    return offenders_df, results
