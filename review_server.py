"""Web page for staff to review alerts: "Vrai vol" / "Fausse alerte".

  python review_server.py                   # opens http://localhost:8000
  python review_server.py --export dataset  # copy reviewed clips into dataset/theft and dataset/normal

Labels are saved in output/labels.json. Only standard Python + OpenCV are needed.
Clips are streamed as MJPEG so they play in any browser whatever codec they were saved with.
"""
import argparse
import json
import os
import shutil
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote

import cv2

LABELS = {"theft", "false"}
lock = threading.Lock()


class Store:
    def __init__(self, output_dir: str):
        self.dir = output_dir
        self.alerts_path = os.path.join(output_dir, "alerts.jsonl")
        self.labels_path = os.path.join(output_dir, "labels.json")

    def alerts(self) -> list[dict]:
        out = []
        if os.path.exists(self.alerts_path):
            with open(self.alerts_path, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        a = json.loads(line)
                        a.setdefault("id", a.get("camera", "") + "/" +
                                     os.path.splitext(os.path.basename(a.get("snapshot", "")))[0])
                        out.append(a)
        labels = self.labels()
        for a in out:
            a["label"] = labels.get(a["id"], {}).get("label")
        return sorted(out, key=lambda a: a.get("wall_time", ""), reverse=True)

    def by_id(self, alert_id: str):
        return next((a for a in self.alerts() if a["id"] == alert_id), None)

    def labels(self) -> dict:
        if os.path.exists(self.labels_path):
            with open(self.labels_path, encoding="utf-8") as f:
                return json.load(f)
        return {}

    def set_label(self, alert_id: str, label):
        with lock:
            labels = self.labels()
            if label is None:
                labels.pop(alert_id, None)
            else:
                labels[alert_id] = {"label": label, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
            tmp = self.labels_path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(labels, f, indent=2)
            os.replace(tmp, self.labels_path)


def make_handler(store: Store):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # keep the terminal quiet
            pass

        def _send(self, code, body: bytes, ctype="application/json"):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = unquote(self.path.split("?")[0])
            if path == "/":
                return self._send(200, PAGE.encode(), "text/html; charset=utf-8")
            if path == "/api/alerts":
                return self._send(200, json.dumps(store.alerts()).encode())
            if path.startswith("/snapshot/") or path.startswith("/clip/"):
                kind, alert_id = path[1:].split("/", 1)
                a = store.by_id(alert_id)  # only files referenced by an alert can be served
                f = a and a.get("snapshot" if kind == "snapshot" else "clip")
                if not f or not os.path.isfile(f):
                    return self._send(404, b"not found", "text/plain")
                if kind == "snapshot":
                    with open(f, "rb") as fh:
                        return self._send(200, fh.read(), "image/jpeg")
                return self._stream_clip(f)
            self._send(404, b"not found", "text/plain")

        def do_POST(self):
            if self.path != "/api/label":
                return self._send(404, b"not found", "text/plain")
            try:
                data = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                label = data.get("label")
                if label is not None and label not in LABELS:
                    raise ValueError("bad label")
                if not store.by_id(data["id"]):
                    raise KeyError("unknown alert")
            except Exception as exc:
                return self._send(400, json.dumps({"error": str(exc)}).encode())
            store.set_label(data["id"], label)
            self._send(200, b'{"ok": true}')

        def _stream_clip(self, path):
            cap = cv2.VideoCapture(path)
            fps = cap.get(cv2.CAP_PROP_FPS) or 15
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    h, w = frame.shape[:2]
                    if w > 960:
                        frame = cv2.resize(frame, (960, int(h * 960 / w)))
                    jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                     + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                    time.sleep(1 / fps)
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                cap.release()

    return Handler


def export(store: Store, dataset: str):
    n = {"theft": 0, "normal": 0}
    for a in store.alerts():
        clip = a.get("clip")
        if a["label"] not in LABELS or not clip or not os.path.isfile(clip):
            continue
        folder = "theft" if a["label"] == "theft" else "normal"
        dest = os.path.join(dataset, folder)
        os.makedirs(dest, exist_ok=True)
        target = os.path.join(dest, a["id"].replace("/", "_") + ".mp4")
        if not os.path.exists(target):
            shutil.copy2(clip, target)
            n[folder] += 1
    print(f"Copied {n['theft']} clips to {dataset}/theft and {n['normal']} to {dataset}/normal")
    print(f"Now run:  python evaluate.py --dataset {dataset}")


def main():
    ap = argparse.ArgumentParser(description="Review theft alerts in the browser")
    ap.add_argument("--output", default="output", help="folder containing alerts.jsonl")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1",
                    help="127.0.0.1 = this PC only; 0.0.0.0 = other PCs on the store network")
    ap.add_argument("--export", metavar="DATASET", help="copy labelled clips into DATASET/theft|normal and exit")
    args = ap.parse_args()
    store = Store(args.output)
    if args.export:
        return export(store, args.export)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(store))
    url = f"http://localhost:{args.port}"
    print(f"Review page: {url}   (Ctrl+C to stop)")
    threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Stopped.")


PAGE = r"""<!doctype html>
<html lang="fr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Alertes vol</title>
<style>
:root{--bg:#f4f5f7;--card:#fff;--text:#1d2129;--muted:#667085;--line:#e4e7ec;--theft:#d92d20;--false:#079455;--todo:#dc6803}
@media (prefers-color-scheme:dark){:root{--bg:#111418;--card:#1b1f24;--text:#e6e8eb;--muted:#98a2b3;--line:#2b3139}}
*{box-sizing:border-box}body{margin:0;font:15px/1.4 system-ui,sans-serif;background:var(--bg);color:var(--text)}
header{padding:16px;border-bottom:1px solid var(--line);background:var(--card);position:sticky;top:0;z-index:1}
h1{margin:0 0 10px;font-size:20px}.stats{display:flex;gap:16px;flex-wrap:wrap;color:var(--muted);font-size:14px}
.stats b{color:var(--text);font-size:18px}.tabs{display:flex;gap:6px;margin-top:12px;flex-wrap:wrap}
.tabs button{border:1px solid var(--line);background:none;color:var(--text);padding:6px 12px;border-radius:99px;cursor:pointer}
.tabs button.on{background:var(--text);color:var(--bg)}
main{padding:16px;display:grid;gap:16px;grid-template-columns:repeat(auto-fill,minmax(320px,1fr))}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;overflow:hidden}
.card img{width:100%;display:block;background:#000;aspect-ratio:16/10;object-fit:contain}
.body{padding:12px}.top{display:flex;justify-content:space-between;align-items:center;gap:8px}
.badge{font-size:12px;padding:2px 8px;border-radius:99px;color:#fff}
.b-theft{background:var(--theft)}.b-false{background:var(--false)}.b-todo{background:var(--todo)}
.meta{color:var(--muted);font-size:13px;margin:4px 0 8px}ul{margin:0 0 10px;padding-left:18px;font-size:13px}
.actions{display:flex;gap:8px;flex-wrap:wrap}.actions button{flex:1;padding:9px;border:0;border-radius:8px;color:#fff;font-weight:600;cursor:pointer}
.yes{background:var(--theft)}.no{background:var(--false)}.vid{background:var(--muted)!important}.undo{background:none!important;color:var(--muted)!important;flex:0 0 auto!important}
.empty{color:var(--muted);padding:40px;text-align:center;grid-column:1/-1}
</style></head><body>
<header><h1>Alertes vol à vérifier</h1>
<div class="stats"><span>À vérifier <b id="s-todo">0</b></span><span>Vrais vols <b id="s-theft">0</b></span>
<span>Fausses alertes <b id="s-false">0</b></span><span>Précision <b id="s-prec">–</b></span></div>
<div class="tabs"><button data-f="todo" class="on">À vérifier</button><button data-f="theft">Vrais vols</button>
<button data-f="false">Fausses alertes</button><button data-f="all">Toutes</button></div></header>
<main id="list"></main>
<script>
let alerts=[],filter="todo";
const RULES={concealment:"Main vers le corps après le rayon",skip_checkout:"Sortie sans passer en caisse",loitering:"Reste longtemps au rayon",scanning:"Regarde autour de lui"};
const esc=s=>String(s??"").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
async function load(){alerts=await (await fetch("/api/alerts")).json();render()}
function render(){
  const c={todo:0,theft:0,false:0};alerts.forEach(a=>c[a.label||"todo"]++);
  for(const k in c)document.getElementById("s-"+k).textContent=c[k];
  const d=c.theft+c.false;document.getElementById("s-prec").textContent=d?Math.round(100*c.theft/d)+" %":"–";
  const items=alerts.filter(a=>filter==="all"||(a.label||"todo")===filter);
  const list=document.getElementById("list");
  if(!items.length){list.innerHTML='<div class="empty">Aucune alerte ici.</div>';return}
  list.innerHTML=items.map(a=>{
    const l=a.label||"todo",txt={todo:"À vérifier",theft:"Vrai vol",false:"Fausse alerte"}[l];
    const id=encodeURIComponent(a.id).replace(/%2F/g,"/");
    const ev=(a.events||[]).map(e=>`<li>${esc(RULES[e.rule]||e.rule)} <span class="meta">(${esc(e.t)} s)</span></li>`).join("");
    return `<div class="card" data-id="${esc(a.id)}">
      <img src="/snapshot/${id}" data-snap="/snapshot/${id}" data-clip="/clip/${id}" alt="">
      <div class="body"><div class="top"><b>${esc(a.camera)} · personne ${esc(a.track_id)}</b><span class="badge b-${l}">${txt}</span></div>
      <div class="meta">${esc(a.wall_time)} · risque ${esc(a.score)}</div><ul>${ev}</ul>
      <div class="actions">${a.clip?'<button class="vid">▶ Vidéo</button>':""}
      <button class="yes">Vrai vol</button><button class="no">Fausse alerte</button>
      ${a.label?'<button class="undo" title="Annuler">↺</button>':""}</div></div></div>`}).join("");
}
document.getElementById("list").addEventListener("click",async e=>{
  const card=e.target.closest(".card");if(!card||e.target.tagName!=="BUTTON")return;
  const id=card.dataset.id,img=card.querySelector("img");
  if(e.target.classList.contains("vid")){img.src=img.dataset.clip+"?t="+Date.now();return}
  const label=e.target.classList.contains("yes")?"theft":e.target.classList.contains("no")?"false":null;
  await fetch("/api/label",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({id,label})});
  alerts.find(a=>a.id===id).label=label;render();
});
document.querySelectorAll(".tabs button").forEach(b=>b.onclick=()=>{
  document.querySelectorAll(".tabs button").forEach(x=>x.classList.remove("on"));b.classList.add("on");filter=b.dataset.f;render()});
load();setInterval(()=>{if(!document.querySelector('img[src*="/clip/"]'))load()},15000);
</script></body></html>"""

if __name__ == "__main__":
    main()
