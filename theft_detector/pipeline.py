"""Per-camera processing loop: read frames -> YOLO pose + tracking -> rules -> alerts."""
from __future__ import annotations

import os

import cv2
import numpy as np

from .alerts import AlertManager
from .behavior import BehaviorEngine
from .zones import ZoneMap

ZONE_COLORS = {"shelf": (0, 200, 255), "checkout": (0, 200, 0), "exit": (255, 80, 80)}
SKELETON = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12)]


def _open_source(src):
    src = str(src)
    if src.isdigit():  # webcam index
        backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY  # faster on Windows
        cap = cv2.VideoCapture(int(src), backend)
        if not cap.isOpened():
            raise SystemExit(f"Cannot open webcam {src}. Is it used by another app? Try --source 1")
        return cap
    is_stream = "://" in src
    if not is_stream and not os.path.isfile(src):
        raise SystemExit(f"Video file not found: {os.path.abspath(src)}\n"
                         "Put the video in this folder or give its full path.")
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video source: {src}")
    return cap


def run_camera(cam: dict, cfg: dict, stop_event=None, quiet: bool = False) -> dict:
    """Process one camera/video until it ends. Returns a summary used by evaluate.py."""
    from ultralytics import YOLO  # imported here so rules/tests work without it

    name = cam["name"]
    mcfg = cfg["model"]
    cap = _open_source(cam["source"])  # fail fast before loading the model
    model = YOLO(mcfg["weights"])
    if cam.get("whole_frame"):  # demo: whole image counts as a shelf zone
        w, h = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        zones = ZoneMap.from_config({"shelf": [[[-10, -10], [w + 10, -10], [w + 10, h + 10], [-10, h + 10]]]})
    else:
        zones = ZoneMap.from_config(cam.get("zones"))
    engine = BehaviorEngine(cfg["rules"], zones)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    alerts = AlertManager(cfg["alerts"], name, fps)
    threshold = cfg["alerts"]["score_threshold"]
    disp = cfg.get("display", {})
    writer = None
    frame_idx = 0
    max_score, all_events, n_alerts = 0, [], 0
    log = (lambda *a: None) if quiet else print
    log(f"[{name}] started ({fps:.1f} fps)")

    try:
        while stop_event is None or not stop_event.is_set():
            ok, frame = cap.read()
            if not ok:
                break
            t = frame_idx / fps
            frame_idx += 1

            res = model.track(frame, persist=True, classes=[0], conf=mcfg["confidence"],
                              tracker=mcfg.get("tracker", "bytetrack.yaml"),
                              device=mcfg.get("device", "cpu"), verbose=False)[0]
            dets = []
            if res.boxes is not None and res.boxes.id is not None and res.keypoints is not None:
                boxes = res.boxes.xyxy.cpu().numpy()
                ids = res.boxes.id.int().cpu().tolist()
                kxy = res.keypoints.xy.cpu().numpy()
                kconf = (res.keypoints.conf.cpu().numpy() if res.keypoints.conf is not None
                         else np.ones(kxy.shape[:2]))
                for b, tid, xy, c in zip(boxes, ids, kxy, kconf):
                    dets.append((tid, tuple(b), np.concatenate([xy, c[:, None]], axis=1)))

            for e in engine.update(t, dets):
                all_events.append(e)
                log(f"[{name}] t={t:6.1f}s id={e.track_id} {e.rule} (+{e.score}) {e.detail}")

            annotated = draw(frame, zones, engine, dets, threshold, debug=disp.get("debug", False))
            alerts.push_frame(annotated)
            for p in engine.people.values():
                max_score = max(max_score, p.score)
                if not p.alerted and p.score >= threshold:
                    p.alerted = True
                    rec = alerts.raise_alert(p, annotated, t)
                    n_alerts += 1
                    log(f"[{name}] *** ALERT *** person {p.track_id} score={p.score} -> {rec.get('snapshot')}")

            if disp.get("save_annotated_video"):
                if writer is None:
                    h, w = annotated.shape[:2]
                    path = os.path.join(cfg["alerts"]["output_dir"], f"{name}_annotated.mp4")
                    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                writer.write(annotated)
            if disp.get("show_window"):
                cv2.imshow(f"{name} - press q to quit", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    except KeyboardInterrupt:
        log(f"[{name}] stopped by user")
    finally:
        cv2.destroyAllWindows() if disp.get("show_window") else None
        cap.release()
        if writer:
            writer.release()
    log(f"[{name}] finished after {frame_idx} frames")
    return {"frames": frame_idx, "seconds": frame_idx / fps, "max_score": max_score,
            "alerts": n_alerts, "events": all_events}


def draw(frame, zones: ZoneMap, engine: BehaviorEngine, dets, threshold, debug=False):
    img = frame.copy()
    overlay = img.copy()
    for zname, polys in zones.zones.items():
        color = ZONE_COLORS.get(zname, (200, 200, 200))
        for poly in polys:
            pts = np.array(poly, np.int32)
            cv2.fillPoly(overlay, [pts], color)
            cv2.putText(img, zname, tuple(pts[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    img = cv2.addWeighted(overlay, 0.2, img, 0.8, 0)

    for tid, (x1, y1, x2, y2), kp in dets:
        p = engine.people.get(tid)
        score = p.score if p else 0
        color = (0, 0, 255) if score >= threshold else (0, 165, 255) if score > 0 else (0, 255, 0)
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
        label = f"ID {tid} | risk {score}"
        if p and p.events:
            label += f" | {p.events[-1].rule}"
        cv2.putText(img, label, (int(x1), max(int(y1) - 8, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
        if debug and p:
            d = p.debug
            need = engine.rules.get("concealment", {}).get("min_frames", 0)
            yn = lambda k: "YES" if d.get(k) else "no"
            lines = [f"in shelf: {yn('shelf')}", f"hips visible: {yn('hips')}",
                     f"reached: {yn('reach')}", f"hand on body: {d.get('on_body', 0)}/{need}"]
            for i, txt in enumerate(lines):
                pos = (int(x1) + 5, int(y1) + 22 + 20 * i)
                cv2.putText(img, txt, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 4)
                cv2.putText(img, txt, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        for a, b in SKELETON:
            if kp[a, 2] > 0.3 and kp[b, 2] > 0.3:
                cv2.line(img, tuple(map(int, kp[a, :2])), tuple(map(int, kp[b, :2])), color, 2)
    return img
