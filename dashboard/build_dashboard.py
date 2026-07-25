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

    toast_css = '''
<style id="alert-toast-style">
  #alertToast { position: fixed; right: 24px; bottom: 24px; z-index: 20; width: min(390px, calc(100vw - 32px));
    background: #172334; color: #fff; border-left: 4px solid #e05252; border-radius: 6px;
    box-shadow: 0 10px 28px rgba(23,35,52,.22); padding: 14px 16px; font-family: var(--sans); display:none; }
  #alertToast.show { display:block; animation: toastIn .22s ease-out; }
  #alertToast .toast-head { display:flex; justify-content:space-between; gap:12px; align-items:center; }
  #alertToast .toast-title { font-weight:650; font-size:13px; }
  #alertToast .toast-close { border:0; background:transparent; color:#c7d2df; cursor:pointer; font-size:18px; line-height:1; }
  #alertToast .toast-body { color:#dce5ee; font-size:12px; margin-top:7px; line-height:1.45; }
  #alertToast .toast-risk { color:#ffbf69; font-family:var(--mono); font-size:12px; }
  @keyframes toastIn { from { transform:translateY(10px); opacity:0; } to { transform:none; opacity:1; } }
</style>
'''
    toast_js = '''
<div id="alertToast" role="status" aria-live="polite">
  <div class="toast-head"><div class="toast-title">New anomaly alert</div><button class="toast-close" aria-label="Dismiss">×</button></div>
  <div class="toast-body"></div>
</div>
<script id="alert-toast-script">
(function () {
  const toast = document.getElementById('alertToast');
  if (!toast || !Array.isArray(ALERTS) || ALERTS.length === 0) return;
  const body = toast.querySelector('.toast-body');
  const close = toast.querySelector('.toast-close');
  let cursor = 0, timer;
  function showRecord(a) {
    const type = (a.predicted_type || 'unclassified anomaly').replaceAll('_', ' ');
    body.innerHTML = '<strong>' + a.entity_id + '</strong> · ' + type +
      ' <span class="toast-risk">risk ' + Number(a.risk_score).toFixed(2) + '</span><br>' +
      (a.contributing_factors || []).slice(0, 2).join('; ');
    toast.classList.add('show');
    clearTimeout(timer); timer = setTimeout(() => toast.classList.remove('show'), 5000);
  }
  function showNext() { showRecord(ALERTS[cursor++ % ALERTS.length]); }
  close.addEventListener('click', () => { clearTimeout(timer); toast.classList.remove('show'); });
  showNext();
  if (ALERTS.length > 1) setInterval(showNext, 7000);
  let liveCursor = 0;
  async function pollLiveAlerts() {
    if (location.protocol === 'file:') return;
    try {
      const response = await fetch('/api/alerts?cursor=' + liveCursor, { cache: 'no-store' });
      if (!response.ok) return;
      const payload = await response.json();
      liveCursor = payload.cursor || liveCursor;
      (payload.alerts || []).forEach(showRecord);
    } catch (_) { /* server may be restarting; retry on the next interval */ }
  }
  pollLiveAlerts();
  setInterval(pollLiveAlerts, 2000);
})();
</script>
'''
    if 'id="alert-toast-style"' in html:
        html = re.sub(r'<style id="alert-toast-style">.*?</style>', toast_css.strip(), html, count=1, flags=re.DOTALL)
    else:
        html = html.replace('</head>', toast_css + '</head>')
    if 'id="alert-toast-script"' in html:
        html = re.sub(r'<div id="alertToast".*?</script>', toast_js.strip(), html, count=1, flags=re.DOTALL)
    else:
        html = html.replace('</body>', toast_js + '</body>')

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
