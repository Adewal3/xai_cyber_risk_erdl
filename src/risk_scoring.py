"""
Component 4: Dynamic Risk Scoring and Recommendation Module
(Thesis Chapter 3, section 3.3.4)

Implements the core risk-scoring formula:
    Risk Score = Threat Probability x Asset Criticality x Vulnerability Exposure
each normalised to [0, 1], banded into Low/Medium/High/Critical.

Also implements the recommendation-mapping lookup (Table 3.2 in the thesis),
which translates top-ranked SHAP features into candidate remediation controls.

Asset criticality and vulnerability exposure are NOT present in CICIDS2017 and
must be assigned via a documented, defensible scheme. The scheme below is a
starting point, adjust it and justify your choices explicitly in Chapter 4.
"""

import pandas as pd

# --- Design decision: asset criticality by predicted attack class ---------
# CICIDS2017 class labels vary slightly by source file; normalise to these
# keys when encoding. Values are illustrative starting points on a 0-1 scale
# and should be justified against a stated rationale in Chapter 4 (e.g.
# "web-facing and infiltration-adjacent assets are scored as more critical
# than isolated port-scanning targets because they carry higher potential
# business impact").
ASSET_CRITICALITY_MAP = {
    "BENIGN": 0.10,
    "DoS": 0.60,
    "DDoS": 0.70,
    "PortScan": 0.40,
    "Bot": 0.55,
    "Infiltration": 0.90,
    "Web Attack": 0.80,
    "Heartbleed": 0.85,
    "FTP-Patator": 0.50,
    "SSH-Patator": 0.50,
}
DEFAULT_ASSET_CRITICALITY = 0.50

# --- Design decision: vulnerability exposure by predicted attack class ----
# Also illustrative; a more rigorous version would tie this to actual patch
# status / configuration data, which CICIDS2017 does not provide.
VULNERABILITY_EXPOSURE_MAP = {
    "BENIGN": 0.05,
    "DoS": 0.55,
    "DDoS": 0.55,
    "PortScan": 0.45,
    "Bot": 0.60,
    "Infiltration": 0.75,
    "Web Attack": 0.65,
    "Heartbleed": 0.80,
    "FTP-Patator": 0.50,
    "SSH-Patator": 0.50,
}
DEFAULT_VULNERABILITY_EXPOSURE = 0.50

def _normalize_class_label(label: str) -> str:
    """
    Map fine-grained CICIDS2017 subtypes to their parent category for
    asset criticality / vulnerability exposure lookup. CICIDS2017 splits
    DoS and Web Attack into several fine-grained subtypes (e.g. 'DoS Hulk',
    'Web Attack - Sql Injection'); ASSET_CRITICALITY_MAP and
    VULNERABILITY_EXPOSURE_MAP are defined at the parent-category level,
    so subtypes are normalised here before lookup.
    """
    if label.startswith("DoS") and label != "DDoS":
        return "DoS"
    if label.startswith("Web Attack"):
        return "Web Attack"
    return label

RISK_BANDS = [
    (0.00, 0.25, "Low"),
    (0.25, 0.50, "Medium"),
    (0.50, 0.75, "High"),
    (0.75, 1.01, "Critical"),  # 1.01 upper bound to include a risk score of exactly 1.0
]


def band_for_score(score: float) -> str:
    for low, high, label in RISK_BANDS:
        if low <= score < high:
            return label
    return "Critical"


def compute_risk_score(
    threat_probability: float, predicted_class_label: str
) -> dict:
    """
    Compute the three-factor risk score for a single classified instance.

    threat_probability: the model's predicted probability for the predicted class
                          (from predict_proba), already in [0, 1].
    predicted_class_label: human-readable class label (e.g. "DDoS", "BENIGN")
                             used to look up asset criticality and vulnerability
                             exposure.
    """
    normalized_label = _normalize_class_label(predicted_class_label)
    asset_criticality = ASSET_CRITICALITY_MAP.get(
        normalized_label, DEFAULT_ASSET_CRITICALITY
    )
    vulnerability_exposure = VULNERABILITY_EXPOSURE_MAP.get(
        normalized_label, DEFAULT_VULNERABILITY_EXPOSURE
    )
    risk_score = threat_probability * asset_criticality * vulnerability_exposure

    return {
        "threat_probability": round(threat_probability, 4),
        "asset_criticality": asset_criticality,
        "vulnerability_exposure": vulnerability_exposure,
        "risk_score": round(risk_score, 4),
        "risk_band": band_for_score(risk_score),
    }


# --- Recommendation mapping table (matches thesis Table 3.2 exactly) ------
# Keys are substrings matched (case-insensitive) against the top-ranked SHAP
# feature name for a given instance. Extend cautiously and keep the mapping
# small and well-evidenced, per the scope discussion in Chapter 3 section 3.3.4.
RECOMMENDATION_TABLE = [
    {
        "feature_pattern": "failed_login|login_attempt|auth",
        "shap_feature_label": "Missing / disabled multi-factor authentication",
        "recommended_control": "Enable MFA enforcement on the affected account or service",
        "rationale": (
            "Directly closes the highest-weighted credential-access vector identified "
            "across CICIDS2017 brute-force and infiltration instances."
        ),
    },
    {
        "feature_pattern": "flow_bytes|total_bwd|total_fwd|bwd_packet_length",
        "shap_feature_label": "Anomalous outbound data volume",
        "recommended_control": "Trigger data-loss-prevention (DLP) review and throttle outbound transfer",
        "rationale": (
            "Addresses features associated with exfiltration-pattern attacks "
            "(Infiltration, Botnet classes)."
        ),
    },
    {
        "feature_pattern": "syn_flag|fwd_packets/s|packet_rate",
        "shap_feature_label": "Repeated failed authentication attempts from a single source",
        "recommended_control": "Apply temporary account lockout / IP rate-limiting",
        "rationale": "Targets the dominant SHAP feature in BruteForce-class predictions.",
    },
    {
        "feature_pattern": "destination_port|dst_port",
        "shap_feature_label": "Unusual port-scanning behaviour",
        "recommended_control": "Escalate to network segmentation review",
        "rationale": "Aligns with top features driving PortScan classifications.",
    },
    {
        "feature_pattern": "flow_duration|flow_iat|packet_length_std",
        "shap_feature_label": "High packet-flow asymmetry / flood indicators",
        "recommended_control": "Activate DDoS mitigation / traffic-scrubbing controls",
        "rationale": "Aligns with dominant features in DoS/DDoS classifications.",
    },
]


def map_feature_to_recommendation(top_feature_name: str) -> dict:
    """
    Match a top-ranked SHAP feature name against the recommendation table.
    Returns a fallback "manual review" entry if no pattern matches, rather
    than silently returning nothing, so every instance gets a recorded
    recommendation for Component 5 to act on.
    """
    name_lower = top_feature_name.lower()
    for entry in RECOMMENDATION_TABLE:
        patterns = entry["feature_pattern"].split("|")
        if any(p in name_lower for p in patterns):
            return {
                "matched_feature": top_feature_name,
                "shap_feature_label": entry["shap_feature_label"],
                "recommended_control": entry["recommended_control"],
                "rationale": entry["rationale"],
            }
    return {
        "matched_feature": top_feature_name,
        "shap_feature_label": "No pre-defined mapping for this feature",
        "recommended_control": "Route to manual analyst review (no automated recommendation available)",
        "rationale": (
            "Top feature did not match any entry in the curated recommendation table; "
            "this is expected for features outside the five representative patterns "
            "scoped in Chapter 3 and should be logged for future table expansion."
        ),
    }


def score_and_recommend(
    threat_probability: float, predicted_class_label: str, top_shap_feature: str
) -> dict:
    """
    Convenience wrapper combining risk scoring and recommendation mapping
    for a single classified instance, producing the full Component 4 output
    that feeds Component 5 (human validation).
    """
    risk = compute_risk_score(threat_probability, predicted_class_label)
    recommendation = map_feature_to_recommendation(top_shap_feature)
    return {**risk, **recommendation, "predicted_class": predicted_class_label}
