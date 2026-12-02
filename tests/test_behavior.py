import numpy as np
import yaml

from theft_detector.behavior import BehaviorEngine
from theft_detector.zones import ZoneMap, point_in_polygon

CFG = yaml.safe_load(open("config.yaml"))
ZONES = ZoneMap.from_config({
    "shelf": [[[0, 0], [300, 0], [300, 400], [0, 400]]],
    "checkout": [[[400, 0], [500, 0], [500, 400], [400, 400]]],
    "exit": [[[600, 0], [700, 0], [700, 400], [600, 400]]],
})


def pose(cx, wrist=None, nose_dx=0.0):
    """Standing person centred at cx, bbox y 100..380 (feet at 380). Arms hanging by default."""
    kp = np.zeros((17, 3))
    kp[:, 2] = 0.9
    kp[0, :2] = [cx + nose_dx, 120]          # nose
    kp[5, :2] = [cx - 30, 160]; kp[6, :2] = [cx + 30, 160]   # shoulders
    kp[11, :2] = [cx - 25, 260]; kp[12, :2] = [cx + 25, 260]  # hips
    kp[9, :2] = [cx - 40, 270]; kp[10, :2] = [cx + 40, 270]   # wrists hanging beside hips
    if wrist == "reach":
        kp[10, :2] = [cx + 120, 180]
    elif wrist == "pocket":
        kp[10, :2] = [cx + 10, 255]
    return kp


def det(cx, **kw):
    return (1, (cx - 50, 100, cx + 50, 380), pose(cx, **kw))


def run(seq, fps=10):
    eng = BehaviorEngine(CFG["rules"], ZONES)
    events = []
    for i, d in enumerate(seq):
        events += eng.update(i / fps, [d])
    return eng, [e.rule for e in events]


def test_point_in_polygon():
    sq = [(0, 0), (10, 0), (10, 10), (0, 10)]
    assert point_in_polygon((5, 5), sq) and not point_in_polygon((15, 5), sq)


def test_normal_shopper_no_events():
    seq = [det(150)] * 50 + [det(450)] * 20 + [det(650)] * 5   # shelf -> checkout -> exit
    eng, rules = run(seq)
    assert rules == []
    assert eng.people[1].score == 0


def test_hanging_arms_are_not_concealment():
    _, rules = run([det(150, wrist="reach")] * 5 + [det(150)] * 40)
    assert "concealment" not in rules


def test_reach_then_pocket_is_concealment():
    _, rules = run([det(150, wrist="reach")] * 5 + [det(150, wrist="pocket")] * 10)
    assert rules == ["concealment"]


def test_pocket_without_reach_is_ignored():
    _, rules = run([det(150, wrist="pocket")] * 30)
    assert "concealment" not in rules


def test_skip_checkout():
    _, rules = run([det(150)] * 20 + [det(650)] * 5)
    assert rules == ["skip_checkout"]


def test_concealment_plus_skip_checkout_crosses_alert_threshold():
    seq = [det(150, wrist="reach")] * 5 + [det(150, wrist="pocket")] * 10 + [det(650)] * 3
    eng, rules = run(seq)
    assert rules == ["concealment", "skip_checkout"]
    assert eng.people[1].score >= CFG["alerts"]["score_threshold"]


def test_loitering():
    _, rules = run([det(150)] * (CFG["rules"]["loitering"]["seconds"] * 10 + 5))
    assert rules == ["loitering"]


def test_head_scanning():
    seq = [det(150, nose_dx=(20 if i % 2 else -20)) for i in range(20)]
    _, rules = run(seq, fps=2)
    assert "scanning" in rules


def test_debug_info_explains_missing_hips():
    kp = pose(150, wrist="reach")
    kp[11, 2] = kp[12, 2] = 0.0          # hips not visible (person too close to webcam)
    eng = BehaviorEngine(CFG["rules"], ZONES)
    for i in range(20):
        eng.update(i / 10, [(1, (100, 100, 200, 380), kp)])
    d = eng.people[1].debug
    assert d["shelf"] and not d["hips"] and eng.people[1].score == 0


def test_evaluation_metrics():
    from theft_detector.evaluation import best, metrics_at, rule_counts, sweep
    res = [{"label": "theft", "max_score": 90, "rules": ["concealment", "skip_checkout"]},
           {"label": "theft", "max_score": 40, "rules": ["concealment"]},
           {"label": "normal", "max_score": 0, "rules": []},
           {"label": "normal", "max_score": 50, "rules": ["skip_checkout"]}]
    m = metrics_at(res, 60)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (1, 0, 1, 2)
    assert m["precision"] == 1.0 and m["recall"] == 0.5
    m = metrics_at(res, 40)
    assert (m["tp"], m["fp"]) == (2, 1) and m["recall"] == 1.0
    assert best(sweep(res, [40, 60, 100]))["threshold"] in (40, 60)
    assert rule_counts(res)["normal"]["skip_checkout"] == 1
