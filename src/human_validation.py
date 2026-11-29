"""
Component 5: Human Validation and Analyst Review Layer
(Thesis Chapter 3, section 3.3.5)

Presents a scored, explained, and control-mapped instance to a reviewer and
records one of three decisions: accept, override, or escalate. In this
scaffold, `simulate_analyst_decision` stands in for a real analyst during
development/testing; `record_human_decision` is the function you'd call from
an actual review interface (or, for the dissertation demonstration, from a
manual review pass over a sample of instances, per the future-work scoping
in Chapter 3 section 3.3.5).
"""

import random
from datetime import datetime, timezone

RANDOM_SEED = 42
VALID_DECISIONS = {"accept", "override", "escalate"}


def record_human_decision(
    instance_id: str,
    erdl_output: dict,
    decision: str,
    reviewer_id: str,
    override_action: str = None,
    notes: str = "",
) -> dict:
    """
    Record a single analyst decision against a Component 4 output.

    decision must be one of: "accept", "override", "escalate".
    override_action is required (and only meaningful) when decision == "override".
    """
    if decision not in VALID_DECISIONS:
        raise ValueError(f"decision must be one of {VALID_DECISIONS}, got '{decision}'")
    if decision == "override" and not override_action:
        raise ValueError("override_action is required when decision == 'override'")

    record = {
        "instance_id": instance_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "reviewer_id": reviewer_id,
        "predicted_class": erdl_output.get("predicted_class"),
        "risk_score": erdl_output.get("risk_score"),
        "risk_band": erdl_output.get("risk_band"),
        "recommended_control": erdl_output.get("recommended_control"),
        "decision": decision,
        "override_action": override_action if decision == "override" else None,
        "notes": notes,
    }
    return record

def real_analyst_decision(erdl_output: dict, reviewer_id: str) -> dict:
    """
    Presents a single ERDL Component 4 output to a human reviewer via the
    console and records their actual decision. Used to generate the
    Chapter 5 results, replacing simulate_analyst_decision once the pipeline
    has been validated end to end (see Chapter 3 section 3.3.5).
    """
    print("=" * 60)
    print(f"Instance ID:          {erdl_output.get('instance_id')}")
    print(f"Predicted class:      {erdl_output.get('predicted_class')}")
    print(f"Threat probability:   {erdl_output.get('threat_probability')}")
    print(f"Risk score:           {erdl_output.get('risk_score')}")
    print(f"Risk band:            {erdl_output.get('risk_band')}")
    print(f"Top SHAP feature:     {erdl_output.get('matched_feature')}")
    print(f"Recommended control:  {erdl_output.get('recommended_control')}")
    print("=" * 60)

    decision = ""
    while decision not in VALID_DECISIONS:
        decision = input("Your decision (accept / override / escalate): ").strip().lower()

    override_action = None
    if decision == "override":
        override_action = input("Override action (what should happen instead?): ").strip()

    notes = input("Notes / rationale (optional, press Enter to skip): ").strip()

    return record_human_decision(
        instance_id=erdl_output.get("instance_id", "UNSPECIFIED"),
        erdl_output=erdl_output,
        decision=decision,
        reviewer_id=reviewer_id,
        override_action=override_action,
        notes=notes,
    )


def simulate_analyst_decision(erdl_output: dict, seed: int = RANDOM_SEED) -> dict:
    """
    FOR DEVELOPMENT/TESTING ONLY. Simulates an analyst decision so the
    pipeline can be run end to end before a real review process is in place.
    Do not use simulated decisions in the Chapter 5 results, only decisions
    from an actual review pass (see Chapter 3 section 3.3.5 future-work note).

    Decision logic: critical/high risk scores are mostly accepted (the
    recommendation is trusted), medium risk instances are occasionally
    overridden, and a small fraction of all instances are escalated,
    loosely mirroring realistic analyst behaviour for demonstration purposes.
    """
    rng = random.Random(seed)
    band = erdl_output.get("risk_band", "Medium")

    roll = rng.random()
    if band in ("Critical", "High"):
        if roll < 0.85:
            return record_human_decision(
                instance_id=erdl_output.get("instance_id", "UNSPECIFIED"),
                erdl_output=erdl_output,
                decision="accept",
                reviewer_id="SIMULATED",
                notes="Simulated decision for pipeline testing.",
            )
        elif roll < 0.95:
            return record_human_decision(
                instance_id=erdl_output.get("instance_id", "UNSPECIFIED"),
                erdl_output=erdl_output,
                decision="escalate",
                reviewer_id="SIMULATED",
                notes="Simulated decision for pipeline testing.",
            )
        else:
            return record_human_decision(
                instance_id=erdl_output.get("instance_id", "UNSPECIFIED"),
                erdl_output=erdl_output,
                decision="override",
                reviewer_id="SIMULATED",
                override_action="Manual isolation of host pending investigation",
                notes="Simulated decision for pipeline testing.",
            )
    else:
        if roll < 0.6:
            return record_human_decision(
                instance_id=erdl_output.get("instance_id", "UNSPECIFIED"),
                erdl_output=erdl_output,
                decision="accept",
                reviewer_id="SIMULATED",
                notes="Simulated decision for pipeline testing.",
            )
        else:
            return record_human_decision(
                instance_id=erdl_output.get("instance_id", "UNSPECIFIED"),
                erdl_output=erdl_output,
                decision="override",
                reviewer_id="SIMULATED",
                override_action="Downgraded to monitoring only, deemed low business impact",
                notes="Simulated decision for pipeline testing.",
            )
