"""Rule-based behavior analysis per tracked person.

Input each frame: track id, bounding box, 17 COCO pose keypoints.
Output: list of Events (rule hits) and the person's cumulative suspicion score.

COCO keypoint indices used:
  0 nose, 3/4 ears, 5/6 shoulders, 7/8 elbows, 9/10 wrists, 11/12 hips
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .zones import ZoneMap

NOSE, L_EAR, R_EAR = 0, 3, 4
L_SH, R_SH, L_WR, R_WR, L_HIP, R_HIP = 5, 6, 9, 10, 11, 12
KP_CONF = 0.3          # minimum keypoint confidence to trust it
TRACK_TTL = 5.0        # seconds before a lost track is forgotten


@dataclass
class Event:
    track_id: int
    rule: str
    score: int
    time: float
    detail: str = ""


@dataclass
class PersonState:
    track_id: int
    first_seen: float
    last_seen: float = 0.0
    bbox: tuple = (0, 0, 0, 0)
    score: int = 0
    visited: set = field(default_factory=set)
    events: list = field(default_factory=list)
    shelf_enter: float | None = None
    loiter_fired: bool = False
    skip_checkout_fired: bool = False
    last_reach: float = -1e9
    on_torso_frames: int = 0
    last_conceal: float = -1e9
    head_dirs: deque = field(default_factory=lambda: deque(maxlen=300))  # (time, -1|+1)
    scan_last_fired: float = -1e9
    alerted: bool = False
    debug: dict = field(default_factory=dict)  # what the rules saw last frame (for --demo overlay)


def _ok(kp: np.ndarray, *idx: int) -> bool:
    return all(kp[i, 2] >= KP_CONF for i in idx)


class BehaviorEngine:
    def __init__(self, rules: dict, zones: ZoneMap):
        self.rules = rules
        self.zones = zones
        self.people: dict[int, PersonState] = {}

    # ------------------------------------------------------------------ API
    def update(self, t: float, detections: list[tuple[int, tuple, np.ndarray]]) -> list[Event]:
        """detections: [(track_id, (x1,y1,x2,y2), keypoints[17,3] = x,y,conf)]"""
        events: list[Event] = []
        for tid, bbox, kp in detections:
            p = self.people.get(tid)
            if p is None:
                p = self.people[tid] = PersonState(tid, first_seen=t)
            p.last_seen, p.bbox = t, bbox
            events += self._analyze(p, t, bbox, np.asarray(kp, dtype=float))
        # forget stale tracks
        for tid in [k for k, v in self.people.items() if t - v.last_seen > TRACK_TTL]:
            del self.people[tid]
        for e in events:
            p = self.people[e.track_id]
            p.score += e.score
            p.events.append(e)
        return events

    # ------------------------------------------------------------ internals
    def _analyze(self, p: PersonState, t: float, bbox, kp) -> list[Event]:
        x1, y1, x2, y2 = bbox
        feet = ((x1 + x2) / 2, y2)
        here = self.zones.zones_at(feet)
        p.visited |= here
        in_shelf = "shelf" in here
        p.debug["shelf"] = in_shelf
        body_h = max(y2 - y1, 1.0)
        out: list[Event] = []

        # --- loitering --------------------------------------------------
        r = self.rules.get("loitering", {})
        if in_shelf:
            if p.shelf_enter is None:
                p.shelf_enter = t
            if r.get("enabled") and not p.loiter_fired and t - p.shelf_enter >= r["seconds"]:
                p.loiter_fired = True
                out.append(Event(p.track_id, "loitering", r["score"], t,
                                 f"{t - p.shelf_enter:.0f}s in shelf zone"))
        else:
            p.shelf_enter = None

        # --- concealment (reach -> hand onto torso) ----------------------
        r = self.rules.get("concealment", {})
        if r.get("enabled"):
            out += self._concealment(p, t, kp, body_h, r, near_shelf="shelf" in p.visited)

        # --- head scanning ------------------------------------------------
        r = self.rules.get("scanning", {})
        if r.get("enabled") and in_shelf:
            out += self._scanning(p, t, kp, r)

        # --- skip checkout -------------------------------------------------
        r = self.rules.get("skip_checkout", {})
        if (r.get("enabled") and not p.skip_checkout_fired and "exit" in here
                and "shelf" in p.visited and "checkout" not in p.visited):
            p.skip_checkout_fired = True
            out.append(Event(p.track_id, "skip_checkout", r["score"], t,
                             "reached exit after shelves without visiting checkout"))
        return out

    def _concealment(self, p, t, kp, body_h, r, near_shelf) -> list[Event]:
        p.debug["hips"] = _ok(kp, L_SH, R_SH, L_HIP, R_HIP)
        p.debug["reach"] = t - p.last_reach <= r["reach_window_seconds"]
        p.debug["on_body"] = 0
        if not near_shelf or not p.debug["hips"]:
            p.on_torso_frames = 0
            return []
        sh = [kp[L_SH, :2], kp[R_SH, :2]]
        # reaching: wrist far sideways from its shoulder, or raised above shoulder
        for wr, s in ((L_WR, sh[0]), (R_WR, sh[1])):
            if _ok(kp, wr):
                dx = abs(kp[wr, 0] - s[0])
                if dx > r["reach_ratio"] * body_h or kp[wr, 1] < s[1]:
                    p.last_reach = t
        # hand on torso: wrist horizontally over the torso (not hanging beside it)
        # and vertically between shoulders and slightly below hips (pockets/waistband)
        xs = [kp[i, 0] for i in (L_SH, R_SH, L_HIP, R_HIP)]
        ys = [kp[i, 1] for i in (L_SH, R_SH, L_HIP, R_HIP)]
        torso_w = max(max(xs) - min(xs), 1.0)
        y_margin = r["torso_margin"] * torso_w
        on_torso = any(
            _ok(kp, wr)
            and min(xs) < kp[wr, 0] < max(xs)
            and min(ys) <= kp[wr, 1] <= max(ys) + y_margin
            for wr in (L_WR, R_WR)
        )
        p.on_torso_frames = p.on_torso_frames + 1 if on_torso else 0
        p.debug["reach"] = t - p.last_reach <= r["reach_window_seconds"]
        p.debug["on_body"] = p.on_torso_frames
        if (p.on_torso_frames >= r["min_frames"]
                and t - p.last_reach <= r["reach_window_seconds"]
                and t - p.last_conceal >= r["cooldown_seconds"]):
            p.last_conceal = t
            p.on_torso_frames = 0
            return [Event(p.track_id, "concealment", r["score"], t,
                          "reached toward shelf then hand moved to body/pocket")]
        return []

    def _scanning(self, p, t, kp, r) -> list[Event]:
        if not _ok(kp, NOSE, L_SH, R_SH):
            return []
        center = (kp[L_SH, 0] + kp[R_SH, 0]) / 2
        width = abs(kp[L_SH, 0] - kp[R_SH, 0]) or 1.0
        off = (kp[NOSE, 0] - center) / width
        if abs(off) < 0.25:              # looking roughly straight
            return []
        d = 1 if off > 0 else -1
        if not p.head_dirs or p.head_dirs[-1][1] != d:
            p.head_dirs.append((t, d))
        recent = [x for x in p.head_dirs if t - x[0] <= r["window_seconds"]]
        flips = max(len(recent) - 1, 0)
        if flips >= r["head_turns"] and t - p.scan_last_fired > r["window_seconds"]:
            p.scan_last_fired = t
            return [Event(p.track_id, "scanning", r["score"], t,
                          f"{flips} head turns in {r['window_seconds']}s")]
        return []
