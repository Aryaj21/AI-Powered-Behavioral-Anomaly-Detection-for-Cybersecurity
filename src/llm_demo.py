#!/usr/bin/env python3
"""
Demo: LLM-enhanced alert explanations.

Shows the difference between technical explanations and LLM-generated narratives.
Run this after pip install -r requirements-optional.txt

    python src/llm_demo.py
"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from llm_explainer import explain_alert

# Example alert data (as would come from the classifier)
alert_example = {
    "predicted_type": "credential_stuffing",
    "predicted_type_confidence": 0.97,
    "risk_score": 0.75,
    "rule_flags": [
        "10 distinct accounts from one source IP in 10 min",
        "authentication failed",
    ],
    "model_factors": [
        "failed_auth_1h",
        "distinct_entities_per_ip_10min",
    ],
    "entity_type": "service_account",
    "entity_id": "sa_payment_api",
    "entity_history_length": 42,
    "explanation": (
        "Risk 0.75 = IF(0.93) + Baseline(1.00) + Sequence(0.00) + Rules(3.0). "
        "Type: 'credential_stuffing' (97% confidence). "
        "Rules: 10 distinct accounts from one source IP in 10 min; "
        "authentication failed. "
        "Model: many accounts from one source IP; "
        "alert IAM team; review affected accounts."
    ),
}

print("=" * 80)
print("TECHNICAL EXPLANATION (from classifiers and rules)")
print("=" * 80)
print(alert_example["explanation"])
print()

print("=" * 80)
print("LLM-ENHANCED NARRATIVE (requires gpt4all)")
print("=" * 80)
result = explain_alert(alert_example, include_technical=False)
print(f"Status: {result['llm_status']}")
if result["llm_status"] == "generated":
    print()
    print(result["narrative"])
else:
    print()
    print("LLM not available. To enable:")
    print("  pip install -r requirements-optional.txt")
    print()
    print("Then run this demo again.")

print()
print("=" * 80)
print("ALERT SUMMARY FOR ANALYST DASHBOARD")
print("=" * 80)
print(f"Type: {alert_example['predicted_type']}")
print(f"Risk: {alert_example['risk_score']:.0%}")
print(f"Entity: {alert_example['entity_type']} / {alert_example['entity_id']}")
print(f"History: {alert_example['entity_history_length']} prior sessions")
print()
if result["llm_status"] == "generated":
    print("Analyst-friendly explanation:")
    print(result["narrative"])
