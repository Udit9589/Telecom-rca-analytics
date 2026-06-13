import re
from typing import Any

import pandas as pd

from llm_insights import generate_insight_llm, generate_insight_local
from rca_engine import KPI_THRESHOLDS, get_neighbors


KPI_ALIASES = {
    "prb": "prb_utilization",
    "prb_utilization": "prb_utilization",
    "rrc": "avgRRCuser",
    "avg rrc": "avgRRCuser",
    "rrc user": "avgRRCuser",
    "throughput": "userthpDL",
    "dl throughput": "userthpDL",
    "ul throughput": "userthpUL",
    "dl thp": "userthpDL",
    "ul thp": "userthpUL",
    "availability": "availability",
    "cqi": "cqi",
    "mcs": "mcs",
    "bler": "bler",
    "pathloss": "Pathloss",
    "drop": "drbdroprate",
    "drop rate": "drbdroprate",
    "handover": "intra freq HO failure rate",
    "ho failure": "intra freq HO failure rate",
    "setup failure": "rrcsetupfailure",
}


class TelecomAgentOrchestrator:
    def __init__(
        self,
        kpi_df: pd.DataFrame,
        alarms_df: pd.DataFrame,
        latlon_df: pd.DataFrame,
        params_df: pd.DataFrame,
        offenders_df: pd.DataFrame,
        rca_results: list[dict[str, Any]],
        activity_date: Any,
        lookback: int = 7,
        use_llm: bool = False,
    ):
        self.kpi_df = kpi_df
        self.alarms_df = alarms_df
        self.latlon_df = latlon_df
        self.params_df = params_df
        self.offenders_df = offenders_df
        self.rca_results = rca_results
        self.activity_date = pd.Timestamp(activity_date)
        self.lookback = lookback
        self.use_llm = use_llm
        self.act_kpi = self.kpi_df[self.kpi_df["timestamp"] == self.activity_date].copy()
        self.today_alarms = self.alarms_df[self.alarms_df["timestamp"] == self.activity_date].copy()
        self.cell_ids = sorted(self.kpi_df["cell_id"].dropna().astype(str).unique().tolist())
        self.gnb_ids = sorted(self.kpi_df["Gnbid"].dropna().astype(str).unique().tolist())
        self.rca_map = {row["cell_id"]: row for row in self.rca_results}
        self.offender_cells = set(self.offenders_df["cell_id"].tolist()) if not self.offenders_df.empty else set()
        self.param_cols = ["ssbpowerboost", "A2_Critical", "loadBalancing", "Antenna RET tilt", "cell range"]

    def run(self, query: str) -> dict[str, Any]:
        plan = self._build_plan(query)
        results = []
        for analysis_name in plan["analyses"]:
            if analysis_name == "rag":
                results.append(self._run_rag(query, plan))
            elif analysis_name == "rca":
                results.append(self._run_rca(plan))
            elif analysis_name == "neighbor":
                results.append(self._run_neighbor(plan))
            elif analysis_name == "cluster":
                results.append(self._run_cluster(plan))
            elif analysis_name == "alarm":
                results.append(self._run_alarm(plan))
            elif analysis_name == "parameter":
                results.append(self._run_parameter(plan))
            elif analysis_name == "llm":
                results.append(self._run_llm(plan))

        answer = self._synthesize(query, plan, results)
        provider = "local"
        for result in results:
            if result["module"] == "llm":
                provider_line = next((item for item in result["content"] if str(item).startswith("Provider: ")), None)
                if provider_line:
                    provider_text = str(provider_line).split(":", 1)[1].strip().lower()
                    if "groq" in provider_text:
                        provider = "groq"
                    elif "anthropic" in provider_text:
                        provider = "anthropic"
                    else:
                        provider = "local"
                break
        return {
            "plan": plan,
            "results": results,
            "answer": answer,
            "provider": provider,
        }

    def _build_plan(self, query: str) -> dict[str, Any]:
        q = query.lower()
        cell_id = self._extract_cell_id(query)
        gnbid = self._extract_gnbid(query)
        kpi_name = self._extract_kpi(query)

        analyses = []
        reasons = []

        if any(token in q for token in ["worst", "top", "bottom", "highest", "lowest", "average", "avg", "summary", "show"]):
            analyses.append("rag")
            reasons.append("Query asks for ranked, summary, or aggregate data retrieval.")

        if any(token in q for token in ["rca", "root cause", "cause", "offender", "degraded", "deviation"]):
            analyses.append("rca")
            reasons.append("Query references offender or RCA analysis.")

        if any(token in q for token in ["neighbor", "neighbour", "compare", "vs", "nearby"]):
            analyses.append("neighbor")
            reasons.append("Query asks for neighbor comparison.")

        if any(token in q for token in ["cluster", "gnb", "site"]):
            analyses.append("cluster")
            reasons.append("Query asks for cluster or gNB-level analysis.")

        if any(token in q for token in ["alarm", "critical", "major", "warning", "minor"]):
            analyses.append("alarm")
            reasons.append("Query references alarms.")

        if any(token in q for token in ["parameter", "tilt", "load balancing", "ssb", "cell range", "a2_critical"]):
            analyses.append("parameter")
            reasons.append("Query references parameters or configuration changes.")

        if any(token in q for token in ["why", "explain", "recommend", "action", "insight"]):
            analyses.append("llm")
            reasons.append("Query asks for interpretation or recommendations.")

        if cell_id and "rca" not in analyses:
            analyses.append("rca")
            reasons.append("Cell-specific query benefits from RCA context.")

        if cell_id and "neighbor" not in analyses and "cluster" not in analyses and kpi_name:
            analyses.extend(["neighbor", "cluster"])
            reasons.append("Cell and KPI are present, so spatial spread checks are relevant.")

        if not analyses:
            analyses.append("rag")
            reasons.append("No explicit module requested; defaulting to dataset retrieval.")

        ordered = []
        for name in ["rag", "rca", "neighbor", "cluster", "alarm", "parameter", "llm"]:
            if name in analyses and name not in ordered:
                ordered.append(name)

        return {
            "query": query,
            "cell_id": cell_id,
            "gnbid": gnbid,
            "kpi_name": kpi_name,
            "analyses": ordered,
            "reasons": reasons,
        }

    def _extract_cell_id(self, query: str) -> str | None:
        query_upper = query.upper()
        for cell_id in self.cell_ids:
            if cell_id.upper() in query_upper:
                return cell_id
        return None

    def _extract_gnbid(self, query: str) -> str | None:
        query_upper = query.upper()
        for gnbid in self.gnb_ids:
            if str(gnbid).upper() in query_upper:
                return str(gnbid)
        return None

    def _extract_kpi(self, query: str) -> str | None:
        q = query.lower()
        for alias, kpi_name in KPI_ALIASES.items():
            if alias in q:
                return kpi_name
        for kpi_name in KPI_THRESHOLDS:
            if kpi_name.lower() in q:
                return kpi_name
        return None

    def _run_rag(self, query: str, plan: dict[str, Any]) -> dict[str, Any]:
        q = query.lower()
        context_parts = []

        if any(token in q for token in ["worst", "top", "bottom", "lowest", "highest"]):
            if "throughput" in q or "thp" in q:
                table = self.act_kpi.nsmallest(5, "userthpDL")[["cell_id", "Gnbid", "userthpDL", "userthpUL", "prb_utilization"]]
                context_parts.append("Top 5 worst cells by DL throughput:\n" + table.to_string(index=False))
            elif "prb" in q:
                table = self.act_kpi.nlargest(5, "prb_utilization")[["cell_id", "prb_utilization", "avgRRCuser"]]
                context_parts.append("Top 5 cells by PRB utilization:\n" + table.to_string(index=False))
            elif "availability" in q:
                table = self.act_kpi.nsmallest(5, "availability")[["cell_id", "availability"]]
                context_parts.append("Top 5 cells by lowest availability:\n" + table.to_string(index=False))

        if "average" in q or "avg" in q:
            if "prb" in q:
                context_parts.append(f"Average PRB utilization today: {self.act_kpi['prb_utilization'].mean():.2f}%")
            if "throughput" in q or "thp" in q:
                context_parts.append(f"Average DL throughput today: {self.act_kpi['userthpDL'].mean():.2f} Mbps")
            if "availability" in q:
                context_parts.append(f"Average availability today: {self.act_kpi['availability'].mean():.2f}%")

        if "rca" in q and "frequent" in q and self.rca_results:
            counts = pd.Series([row["rca"] for row in self.rca_results]).value_counts()
            context_parts.append("RCA frequency distribution:\n" + counts.to_string())

        if "gnb" in q and ("offender" in q or "worst" in q) and not self.offenders_df.empty:
            counts = self.offenders_df.groupby("Gnbid").size().sort_values(ascending=False)
            context_parts.append("Offenders per GNB:\n" + counts.to_string())

        if not context_parts:
            context_parts.append(
                f"Dataset summary for {self.activity_date.date()}:\n"
                f"- Total cells: {self.kpi_df['cell_id'].nunique()}\n"
                f"- Offender cells: {len(self.offenders_df)}\n"
                f"- Alarms today: {len(self.today_alarms)}\n"
                f"- Avg PRB: {self.act_kpi['prb_utilization'].mean():.1f}%\n"
                f"- Avg DL Thp: {self.act_kpi['userthpDL'].mean():.1f} Mbps\n"
                f"- Avg Availability: {self.act_kpi['availability'].mean():.2f}%"
            )

        return {
            "module": "rag",
            "title": "Dataset Retrieval",
            "content": context_parts,
        }

    def _run_rca(self, plan: dict[str, Any]) -> dict[str, Any]:
        cell_id = plan["cell_id"]
        if cell_id and cell_id in self.rca_map:
            cell_result = self.rca_map[cell_id]
            deviated = ", ".join([f"{item['kpi']}={item['value']}" for item in cell_result["deviated_kpis"][:5]])
            return {
                "module": "rca",
                "title": f"RCA for {cell_id}",
                "content": [
                    f"RCA: {cell_result['rca']}",
                    f"Confidence: {cell_result['confidence']:.2f}",
                    f"Deviated KPIs: {deviated}",
                    f"Active alarms: {len(cell_result['alarms'])}",
                ],
                "cell_result": cell_result,
            }

        if not self.offenders_df.empty:
            top_off = self.offenders_df.nlargest(5, "n_deviated")[["cell_id", "Gnbid", "n_deviated"]]
            return {
                "module": "rca",
                "title": "RCA Summary",
                "content": [
                    f"Total offenders on activity date: {len(self.offenders_df)}",
                    "Top offenders by number of KPI deviations:",
                    top_off.to_string(index=False),
                ],
            }

        return {
            "module": "rca",
            "title": "RCA Summary",
            "content": ["No offender cells were detected on the activity date."],
        }

    def _run_neighbor(self, plan: dict[str, Any]) -> dict[str, Any]:
        cell_id = plan["cell_id"]
        if not cell_id:
            return {
                "module": "neighbor",
                "title": "Neighbor Analysis",
                "content": ["No cell was identified in the query, so neighbor analysis could not be targeted."],
            }

        neighbors = get_neighbors(cell_id, self.latlon_df, n=5)
        if not neighbors:
            return {
                "module": "neighbor",
                "title": f"Neighbor Analysis for {cell_id}",
                "content": ["No neighbor cells were found in the location dataset."],
            }

        content = [f"Top 5 neighbors for {cell_id}: {', '.join(neighbors)}"]
        neighbor_kpis = self.act_kpi[self.act_kpi["cell_id"].isin([cell_id] + neighbors)][
            ["cell_id", "prb_utilization", "avgRRCuser", "userthpDL", "availability", "cqi"]
        ]
        content.append(neighbor_kpis.to_string(index=False))

        kpi_name = plan["kpi_name"]
        if kpi_name and kpi_name in self.act_kpi.columns:
            same_deviation = []
            for neighbor in neighbors:
                row = self.act_kpi[self.act_kpi["cell_id"] == neighbor]
                if not row.empty:
                    value = row.iloc[0][kpi_name]
                    if self._is_kpi_deviated(kpi_name, value):
                        same_deviation.append(f"{neighbor} ({value:.2f})")
            if same_deviation:
                content.append(
                    f"The selected KPI `{kpi_name}` is also deviated in neighbors: {', '.join(same_deviation)}."
                )
            else:
                content.append(f"The selected KPI `{kpi_name}` is not deviated in the top 5 neighbors.")

        return {
            "module": "neighbor",
            "title": f"Neighbor Analysis for {cell_id}",
            "content": content,
        }

    def _run_cluster(self, plan: dict[str, Any]) -> dict[str, Any]:
        cell_id = plan["cell_id"]
        gnbid = plan["gnbid"]
        if not gnbid and cell_id:
            row = self.act_kpi[self.act_kpi["cell_id"] == cell_id]
            if not row.empty:
                gnbid = str(row.iloc[0]["Gnbid"])

        if not gnbid:
            return {
                "module": "cluster",
                "title": "Cluster Analysis",
                "content": ["No target gNB could be derived from the query."],
            }

        cluster_cells = self.act_kpi[self.act_kpi["Gnbid"].astype(str) == str(gnbid)]["cell_id"].tolist()
        cluster_offenders = self.offenders_df[self.offenders_df["Gnbid"].astype(str) == str(gnbid)]
        health_score = 0.0
        if cluster_cells:
            health_score = (1 - (len(cluster_offenders) / len(cluster_cells))) * 100

        content = [
            f"GNB cluster: {gnbid}",
            f"Cells in cluster on activity date: {len(cluster_cells)}",
            f"Offenders in cluster: {len(cluster_offenders)}",
            f"Cluster health score: {health_score:.1f}%",
        ]
        if not cluster_offenders.empty:
            content.append(cluster_offenders[["cell_id", "n_deviated"]].to_string(index=False))

        kpi_name = plan["kpi_name"]
        if cell_id and kpi_name and kpi_name in self.act_kpi.columns:
            peers = [peer for peer in cluster_cells if peer != cell_id]
            same_deviation = []
            for peer in peers:
                row = self.act_kpi[self.act_kpi["cell_id"] == peer]
                if not row.empty:
                    value = row.iloc[0][kpi_name]
                    if self._is_kpi_deviated(kpi_name, value):
                        same_deviation.append(f"{peer} ({value:.2f})")
            if same_deviation:
                content.append(
                    f"The selected KPI `{kpi_name}` is also deviated in cluster peers: {', '.join(same_deviation)}."
                )
            else:
                content.append(f"The selected KPI `{kpi_name}` is not deviated in the rest of the cluster.")

        return {
            "module": "cluster",
            "title": f"Cluster Analysis for GNB {gnbid}",
            "content": content,
        }

    def _run_alarm(self, plan: dict[str, Any]) -> dict[str, Any]:
        cell_id = plan["cell_id"]
        if cell_id:
            alarms = self.today_alarms[self.today_alarms["cell_id"] == cell_id][["alarm_name", "severity", "status"]]
            if alarms.empty:
                content = [f"No alarms are active for {cell_id} on {self.activity_date.date()}."]
            else:
                content = [f"Active alarms for {cell_id} on {self.activity_date.date()}:", alarms.to_string(index=False)]
            return {
                "module": "alarm",
                "title": f"Alarm Analysis for {cell_id}",
                "content": content,
            }

        severity_counts = self.today_alarms["severity"].value_counts()
        return {
            "module": "alarm",
            "title": "Alarm Analysis",
            "content": [
                f"Total alarms today: {len(self.today_alarms)}",
                "Severity distribution:",
                severity_counts.to_string() if not severity_counts.empty else "No alarms today.",
            ],
        }

    def _run_parameter(self, plan: dict[str, Any]) -> dict[str, Any]:
        cell_id = plan["cell_id"]
        if not cell_id:
            return {
                "module": "parameter",
                "title": "Parameter Analysis",
                "content": ["Parameter analysis requires a target cell in the query."],
            }

        cell_params = self.params_df[self.params_df["cell_id"] == cell_id].sort_values("timestamp")
        changes = self._detect_parameter_changes(cell_params, change_date=self.activity_date)
        content = [f"Parameter review for {cell_id} on {self.activity_date.date()}."]
        if changes.empty:
            content.append("No parameter changes were detected on the activity date.")
        else:
            content.append("Parameter changes on activity date:")
            content.append(changes.to_string(index=False))

        snapshot = cell_params[cell_params["timestamp"] == self.activity_date]
        if not snapshot.empty:
            content.append("Current parameter snapshot:")
            content.append(snapshot[self.param_cols].to_string(index=False))

        return {
            "module": "parameter",
            "title": f"Parameter Analysis for {cell_id}",
            "content": content,
        }

    def _run_llm(self, plan: dict[str, Any]) -> dict[str, Any]:
        cell_id = plan["cell_id"]
        if not cell_id or cell_id not in self.rca_map:
            return {
                "module": "llm",
                "title": "LLM Insight",
                "content": ["LLM insight was skipped because no RCA-backed cell target was found."],
            }

        cell_result = self.rca_map[cell_id]
        if self.use_llm:
            insight = generate_insight_llm(cell_result, self.params_df, self.activity_date)
        else:
            insight = generate_insight_local(cell_result, self.params_df, self.activity_date)

        return {
            "module": "llm",
            "title": f"Insight for {cell_id}",
            "content": [
                "Provider: " + insight.get("llm_provider", "local"),
                insight.get("basic_observation", ""),
                insight.get("root_cause_explanation", ""),
                insight.get("impact_analysis", ""),
                "Recommendations: " + "; ".join(insight.get("recommendations", [])[:3]),
                "Preventive: " + insight.get("preventive", ""),
            ],
        }

    def _detect_parameter_changes(self, cell_params_df: pd.DataFrame, change_date: Any | None = None) -> pd.DataFrame:
        rows = []
        cell_params_df = cell_params_df.sort_values("timestamp").copy()
        for col in self.param_cols:
            prev_series = cell_params_df[col].shift(1)
            changed_mask = prev_series.notna() & cell_params_df[col].ne(prev_series)
            if change_date is not None:
                changed_mask &= cell_params_df["timestamp"].eq(pd.Timestamp(change_date))
            changed_rows = cell_params_df.loc[changed_mask, ["timestamp", "cell_id", "Gnbid", col]]
            for row_idx, row in changed_rows.iterrows():
                rows.append({
                    "Parameter": col,
                    "Changed On": row["timestamp"].strftime("%Y-%m-%d"),
                    "Old Value": prev_series.loc[row_idx],
                    "New Value": row[col],
                })
        return pd.DataFrame(rows)

    def _is_kpi_deviated(self, kpi_name: str, value: Any) -> bool:
        cfg = KPI_THRESHOLDS.get(kpi_name)
        if cfg is None or pd.isna(value):
            return False
        if cfg["dir"] == "high" and cfg["high"] is not None:
            return value > cfg["high"]
        if cfg["dir"] == "low" and cfg["low"] is not None:
            return value < cfg["low"]
        return False

    def _synthesize(self, query: str, plan: dict[str, Any], results: list[dict[str, Any]]) -> str:
        lines = [
            f"### Agent Summary",
            f"- Query: {query}",
            f"- Activity date: {self.activity_date.strftime('%Y-%m-%d')}",
            f"- Routed analyses: {', '.join(plan['analyses'])}",
        ]

        if plan["cell_id"]:
            lines.append(f"- Target cell: {plan['cell_id']}")
        if plan["gnbid"]:
            lines.append(f"- Target gNB: {plan['gnbid']}")
        if plan["kpi_name"]:
            lines.append(f"- Target KPI: {plan['kpi_name']}")

        lines.append("")
        lines.append("### Execution")
        for result in results:
            lines.append(f"#### {result['title']}")
            for item in result["content"]:
                if "\n" in str(item):
                    lines.append("```text")
                    lines.append(str(item))
                    lines.append("```")
                else:
                    lines.append(f"- {item}")
            lines.append("")

        lines.append("### Final Answer")
        if results:
            lines.append("- The agent selected the most relevant analysis modules for the query and combined their outputs above.")
            if plan["cell_id"] and plan["kpi_name"] and any(r["module"] == "neighbor" for r in results):
                lines.append("- Use the neighbor and cluster sections to see whether the issue is localized, spreading to nearby cells, or cluster-wide.")
            if any(r["module"] == "llm" for r in results):
                lines.append("- The insight section adds RCA interpretation and recommended next actions.")
        else:
            lines.append("- No analysis results were produced.")

        return "\n".join(lines)
