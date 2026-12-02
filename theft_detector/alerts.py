"""Alert output: snapshot, pre-event video clip, JSONL log, optional webhook."""
from __future__ import annotations

import json
import os
import threading
import time
import urllib.request
from collections import deque

import cv2


class AlertManager:
    def __init__(self, cfg: dict, camera: str, fps: float):
        self.cfg = cfg
        self.camera = camera
        self.fps = fps or 25.0
        self.dir = os.path.join(cfg.get("output_dir", "output"), camera)
        os.makedirs(self.dir, exist_ok=True)
        self.buffer: deque = deque(maxlen=int(self.fps * cfg.get("save_clip_seconds", 8)))
        self.log_path = os.path.join(cfg.get("output_dir", "output"), "alerts.jsonl")

    def push_frame(self, frame) -> None:
        if self.cfg.get("save_clip_seconds"):
            self.buffer.append(frame.copy())

    def raise_alert(self, person, frame, video_time: float) -> dict:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        base = os.path.join(self.dir, f"{stamp}_id{person.track_id}")
        record = {
            "id": f"{self.camera}/{os.path.basename(base)}",
            "camera": self.camera,
            "track_id": person.track_id,
            "score": person.score,
            "video_time_s": round(video_time, 2),
            "wall_time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "events": [{"rule": e.rule, "t": round(e.time, 2), "detail": e.detail}
                       for e in person.events],
        }
        if self.cfg.get("save_snapshot", True):
            x1, y1, x2, y2 = map(int, person.bbox)
            snap = frame.copy()
            cv2.rectangle(snap, (x1, y1), (x2, y2), (0, 0, 255), 3)
            cv2.imwrite(base + ".jpg", snap)
            record["snapshot"] = base + ".jpg"
        if self.buffer:
            record["clip"] = base + ".mp4"
            frames = list(self.buffer)
            threading.Thread(target=self._write_clip, args=(record["clip"], frames), daemon=True).start()
        with open(self.log_path, "a") as f:
            f.write(json.dumps(record) + "\n")
        if self.cfg.get("webhook_url"):
            threading.Thread(target=self._post, args=(record,), daemon=True).start()
        return record

    def _write_clip(self, path, frames) -> None:
        h, w = frames[0].shape[:2]
        out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (w, h))
        for f in frames:
            out.write(f)
        out.release()

    def _post(self, record) -> None:
        try:
            req = urllib.request.Request(
                self.cfg["webhook_url"], data=json.dumps(record).encode(),
                headers={"Content-Type": "application/json"}, method="POST")
            urllib.request.urlopen(req, timeout=5)
        except Exception as exc:  # never let a webhook crash the camera loop
            print(f"[{self.camera}] webhook failed: {exc}")
