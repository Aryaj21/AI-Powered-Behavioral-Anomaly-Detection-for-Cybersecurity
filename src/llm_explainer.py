"""Local LLM explainer for human-readable alert narratives.

Uses gpt4all (pure Python, no external services) to enhance classification
explanations from technical scores into natural language narratives.
"""
import os
import threading
from typing import Optional

try:
    from gpt4all import GPT4All
    GPT4ALL_AVAILABLE = True
except ImportError:
    GPT4ALL_AVAILABLE = False

from config import OUT_DIR


class LocalLLMExplainer:
    """Lightweight local inference for alert narratives."""

    def __init__(self, model_name="Mistral7B", verbose=False):
        self.model_name = model_name
        self.verbose = verbose
        self.model = None
        self.available = GPT4ALL_AVAILABLE
        self._lock = threading.Lock()
        if self.available:
            try:
                # gpt4all automatically caches models in ~/.cache/gpt4all
                self.model = GPT4All(model_name, verbose=verbose)
            except Exception as e:
                print(f"[LocalLLMExplainer] Warning: Failed to load {model_name}: {e}")
                self.available = False

    def _generate_narrative(self, alert_data: dict) -> str:
        """Generate a human-readable narrative from alert data."""
        if not self.available or self.model is None:
            return self._fallback_narrative(alert_data)

        prompt = f"""Explain this security alert briefly and clearly for an analyst, without jargon:

Attack Type: {alert_data.get('predicted_type', 'unknown')} (confidence: {alert_data.get('predicted_type_confidence', 0):.0%})
Risk Score: {alert_data.get('risk_score', 0):.2f}

Key Signals:
- Rules detected: {'; '.join(alert_data.get('rule_flags', [])) or 'none'}
- Model factors: {'; '.join(alert_data.get('model_factors', [])) or 'none'}
- Entity: {alert_data.get('entity_type', 'unknown')} ({alert_data.get('entity_id', 'unknown')})
- History: {alert_data.get('entity_history_length', 0)} prior sessions

In 2-3 sentences, explain what happened and why it's suspicious:"""

        try:
            with self._lock:
                response = self.model.generate(
                    prompt,
                    max_tokens=150,
                    temp=0.3,  # Lower temp for more deterministic explanations
                )
            return response.strip()
        except Exception as e:
            if self.verbose:
                print(f"[LocalLLMExplainer] Generation failed: {e}")
            return self._fallback_narrative(alert_data)

    def _fallback_narrative(self, alert_data: dict) -> str:
        """Generate a simple human-readable narrative without LLM."""
        attack_type = alert_data.get('predicted_type', 'unknown').replace('_', ' ').title()
        entity_id = alert_data.get('entity_id', 'Unknown')
        entity_type = alert_data.get('entity_type', 'entity')
        rule_flags = alert_data.get('rule_flags', [])
        
        if not rule_flags:
            return f"{attack_type} detected on {entity_type} {entity_id}."
        
        # Create a natural sentence from the first 1-2 rules
        primary_signal = rule_flags[0] if rule_flags else "anomalous activity"
        
        narratives = {
            'Brute Force': f"Multiple failed login attempts detected. {primary_signal}",
            'Credential Stuffing': f"Suspicious account enumeration. {primary_signal}",
            'Impossible Travel': f"User location changed implausibly. {primary_signal}",
            'Lateral Movement': f"Unusual resource access pattern. {primary_signal}",
            'Device Spoofing': f"Device identity mismatch. {primary_signal}",
            'Low And Slow Exfil': f"Suspicious data access pattern. {primary_signal}",
        }
        
        return narratives.get(attack_type, f"{attack_type}. {primary_signal}")

    def explain(self, alert_data: dict) -> dict:
        """Generate both technical and narrative explanations."""
        technical = alert_data.get("explanation", "")
        narrative = self._generate_narrative(alert_data)
        return {
            "technical": technical,
            "narrative": narrative or "",
            "llm_available": self.available,
        }


# Global instance (lazy-loaded on first use)
_explainer = None
_explainer_lock = threading.Lock()


def get_explainer(verbose=False) -> LocalLLMExplainer:
    """Get or initialize the global LLM explainer."""
    global _explainer
    if _explainer is None:
        with _explainer_lock:
            if _explainer is None:
                _explainer = LocalLLMExplainer(verbose=verbose)
    return _explainer


def explain_alert(
    alert_data: dict,
    include_technical: bool = True,
    include_narrative: bool = True,
) -> dict:
    """
    Enhance an alert with LLM-generated narrative explanation.

    Args:
        alert_data: Dict with keys like predicted_type, risk_score, rule_flags, etc.
        include_technical: Include the original technical explanation
        include_narrative: Include LLM narrative (with fallback)

    Returns:
        Dict with 'technical' and 'narrative' keys (or subset)
    """
    explainer = get_explainer()
    result = {}

    if include_technical:
        result["technical"] = alert_data.get("explanation", "")

    if include_narrative:
        # Always generate a narrative - use LLM if available, otherwise use fallback
        narrative = explainer._generate_narrative(alert_data)
        result["narrative"] = narrative or ""
        result["llm_status"] = "generated" if explainer.available and explainer.model else "fallback"
    else:
        result["llm_status"] = "skipped"

    return result
