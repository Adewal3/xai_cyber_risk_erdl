"""
Component 6: Governance, Audit, and Continuous Learning Module
(Thesis Chapter 3, section 3.3.6)

Maintains an append-only audit log linking each decision back to its
originating prediction and explanation (traceability, per Chapter 3 section
3.6.1), aggregates a compliance summary report, and retains analyst
overrides as a feedback signal for future recommendation-mapping refinement.

Consistent with the forensic-XAI literature this design draws on (Hermosilla
et al., 2025, cited in the thesis), SHAP-based explanations are what get
written to the permanent audit record, since they showed stronger fidelity
and stability for auditability than LIME in that comparative study.
"""

import json
import os
from datetime import datetime, timezone

AUDIT_LOG_FIELDS = [
    "audit_id",
    "timestamp_utc",
    "instance_id",
    "predicted_class",
    "threat_probability",
    "risk_score",
    "risk_band",
    "top_shap_feature",
    "recommended_control",
    "reviewer_id",
    "decision",
    "override_action",
]


def build_audit_record(
    instance_id: str,
    erdl_output: dict,
    human_decision_record: dict,
    top_shap_feature: str,
) -> dict:
    """
    Assemble a single immutable audit record from the outputs of
    Components 2-5 for one instance. This is the row that would appear in
    Table 3.3 (the traceability worked example) of the thesis.
    """
    audit_id = f"AUD-{instance_id}"
    record = {
        "audit_id": audit_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "instance_id": instance_id,
        "predicted_class": erdl_output.get("predicted_class"),
        "threat_probability": erdl_output.get("threat_probability"),
        "risk_score": erdl_output.get("risk_score"),
        "risk_band": erdl_output.get("risk_band"),
        "top_shap_feature": top_shap_feature,
        "recommended_control": erdl_output.get("recommended_control"),
        "reviewer_id": human_decision_record.get("reviewer_id"),
        "decision": human_decision_record.get("decision"),
        "override_action": human_decision_record.get("override_action"),
    }
    return record


def append_to_audit_log(record: dict, log_path: str) -> None:
    """
    Append a single audit record to a JSON Lines audit log (one JSON object
    per line). JSON Lines is used rather than a single JSON array so the log
    can be appended to safely without re-writing the whole file.
    """
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def load_audit_log(log_path: str):
    """
    Load an audit log (JSON Lines) into a list of dicts. Returns an empty
    list, not an error, if the log doesn't exist yet.
    """
    if not os.path.exists(log_path):
        return []
    records = []
    with open(log_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def generate_compliance_report(log_path: str) -> dict:
    """
    Aggregate the audit log into a summary compliance report suitable for
    presentation to a risk committee or auditor, per Chapter 3 section 3.3.6.
    """
    import pandas as pd

    records = load_audit_log(log_path)
    if not records:
        return {"total_instances": 0, "message": "No audit records found."}

    df = pd.DataFrame(records)

    report = {
        "total_instances": len(df),
        "decision_breakdown": df["decision"].value_counts().to_dict(),
        "risk_band_breakdown": df["risk_band"].value_counts().to_dict(),
        "override_rate": round((df["decision"] == "override").mean(), 4),
        "escalation_rate": round((df["decision"] == "escalate").mean(), 4),
        "top_recommended_controls": df["recommended_control"].value_counts().head(5).to_dict(),
        "override_reasons": (
            df.loc[df["decision"] == "override", "override_action"]
            .value_counts()
            .to_dict()
        ),
    }
    return report


def extract_override_feedback(log_path: str):
    """
    Extract the subset of audit records where the analyst overrode the
    system's recommendation. This is the feedback signal Chapter 3 section
    3.3.6 describes as feeding future recommendation-mapping refinement and,
    eventually, model retraining, the continuous-learning loop that is
    described architecturally but not executed iteratively in this
    dissertation's experimental timeline.
    """
    records = load_audit_log(log_path)
    overrides = [r for r in records if r.get("decision") == "override"]
    return overrides


def print_compliance_report(report: dict) -> None:
    print("=" * 60)
    print("ERDL COMPLIANCE REPORT")
    print("=" * 60)
    print(f"Total instances reviewed: {report.get('total_instances')}")
    print(f"Decision breakdown:       {report.get('decision_breakdown')}")
    print(f"Risk band breakdown:      {report.get('risk_band_breakdown')}")
    print(f"Override rate:            {report.get('override_rate')}")
    print(f"Escalation rate:          {report.get('escalation_rate')}")
    print(f"Top recommended controls: {report.get('top_recommended_controls')}")
    print(f"Override reasons:         {report.get('override_reasons')}")
    print("=" * 60)
