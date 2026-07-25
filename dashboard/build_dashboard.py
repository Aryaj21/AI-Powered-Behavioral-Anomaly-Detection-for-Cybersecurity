"""
build_dashboard.py
Injects outputs/alerts.json, metrics.json, and entity_histories.json into the
static dashboard template.

Run after src/pipeline.py:
    python3 dashboard/build_dashboard.py
"""
import json
import os
import re

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(BASE, "outputs")
DASH_DIR = os.path.dirname(os.path.abspath(__file__))


def main():
    with open(os.path.join(OUT_DIR, "alerts.json")) as f:
        alerts = json.load(f)
    with open(os.path.join(OUT_DIR, "metrics.json")) as f:
        metrics = json.load(f)
    # Older pipeline runs did not emit history data.  A missing optional
    # panel must not prevent the core alert dashboard from being generated.
    histories_path = os.path.join(OUT_DIR, "entity_histories.json")
    if os.path.exists(histories_path):
        with open(histories_path) as f:
            histories = json.load(f)
    else:
        histories = {}
        print("Note: entity history file not found; history panel will be empty.")

    template_path = os.path.join(DASH_DIR, "template.html")
    if not os.path.exists(template_path):
        template_path = os.path.join(DASH_DIR, "index.html")
    with open(template_path) as f:
        html = f.read()

    payloads = {
        "ALERTS": json.dumps(alerts), "METRICS": json.dumps(metrics),
        "HISTORIES": json.dumps(histories),
    }
    if "__ALERTS_JSON__" in html:
        html = html.replace("__ALERTS_JSON__", payloads["ALERTS"])
        html = html.replace("__METRICS_JSON__", payloads["METRICS"])
        html = html.replace("__HISTORIES_JSON__", payloads["HISTORIES"])
    else:
        html = re.sub(r"const ALERTS = .*?;\s*const METRICS",
                      lambda _: f"const ALERTS = {payloads['ALERTS']};\nconst METRICS", html, count=1, flags=re.DOTALL)
        html = re.sub(r"const METRICS = .*?;\s*const HISTORIES",
                      lambda _: f"const METRICS = {payloads['METRICS']};\nconst HISTORIES", html, count=1, flags=re.DOTALL)
        html = re.sub(r"const HISTORIES = .*?;\s*function fmtPct",
                      lambda _: f"const HISTORIES = {payloads['HISTORIES']};\n\nfunction fmtPct", html, count=1, flags=re.DOTALL)

    dash_out_dir = os.path.join(OUT_DIR, "dashboard")
    os.makedirs(dash_out_dir, exist_ok=True)
    out_path = os.path.join(dash_out_dir, "index.html")
    with open(out_path, "w") as f:
        f.write(html)

    # Convenience copy: this is the file a reviewer should open, rather than
    # template.html (which intentionally contains unreplaced placeholders).
    with open(os.path.join(DASH_DIR, "index.html"), "w") as f:
        f.write(html)

    print(f"Dashboard written to {out_path}")
    print("Open it directly in a browser — no server needed.")


if __name__ == "__main__":
    main()
