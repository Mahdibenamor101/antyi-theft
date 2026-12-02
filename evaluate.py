"""Measure how reliable the detector is on your own labelled videos.

Put videos in two folders:
    dataset/normal/   honest shoppers (any alert here = FALSE ALARM)
    dataset/theft/    theft (real or acted) (no alert here = MISSED THEFT)

  python evaluate.py --dataset dataset --camera aisle-1   # use that camera's zones
  python evaluate.py --dataset dataset --demo             # whole image = shelf (webcam tests)

Prints precision / recall for several alert thresholds and saves
eval_results.csv (one line per video) and eval_report.json.
"""
import argparse
import copy
import csv
import json
import os
import time
from pathlib import Path

import yaml

from theft_detector.evaluation import best, rule_counts, sweep
from theft_detector.pipeline import run_camera

VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".webm"}


def main():
    ap = argparse.ArgumentParser(description="Evaluate the theft detector on labelled videos")
    ap.add_argument("--dataset", default="dataset", help="folder with normal/ and theft/ subfolders")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--camera", help="camera from config whose zones to use (default: first)")
    ap.add_argument("--demo", action="store_true", help="whole image = shelf zone")
    ap.add_argument("--thresholds", default="20,30,40,50,60,70,80,90,100,120")
    ap.add_argument("--out", default="eval_output", help="where to write results")
    ap.add_argument("--save-videos", action="store_true", help="also save annotated videos (slower)")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    cams = cfg["cameras"]
    cam = next((c for c in cams if c["name"] == args.camera), None) if args.camera else cams[0]
    if cam is None:
        raise SystemExit(f"camera '{args.camera}' not in config")

    videos = []
    for label in ("normal", "theft"):
        folder = Path(args.dataset) / label
        videos += [(label, p) for p in sorted(folder.glob("*")) if p.suffix.lower() in VIDEO_EXT]
    if not videos:
        raise SystemExit(f"No videos found. Create {args.dataset}/normal and {args.dataset}/theft "
                         "and put .mp4 files in them.")
    n_theft = sum(v[0] == "theft" for v in videos)
    print(f"{len(videos)} videos: {len(videos) - n_theft} normal, {n_theft} theft\n")

    os.makedirs(args.out, exist_ok=True)
    run_cfg = copy.deepcopy(cfg)
    run_cfg["alerts"].update(output_dir=args.out, save_clip_seconds=0, webhook_url="",
                             score_threshold=10**9)          # no alert files; we only want scores
    run_cfg["display"] = {"show_window": False, "save_annotated_video": args.save_videos}

    results = []
    t0 = time.time()
    for i, (label, path) in enumerate(videos, 1):
        c = dict(cam, name=f"{label}_{path.stem}", source=str(path), whole_frame=args.demo)
        s = run_camera(c, run_cfg, quiet=True)
        rules = [e.rule for e in s["events"]]
        results.append({"video": str(path), "label": label, "max_score": s["max_score"],
                        "seconds": round(s["seconds"], 1), "rules": rules})
        print(f"[{i:>3}/{len(videos)}] {label:<6} score={s['max_score']:>4}  "
              f"{path.name}  {', '.join(sorted(set(rules))) or '-'}")

    rows = sweep(results, [float(x) for x in args.thresholds.split(",")])
    b = best(rows)
    current = cfg["alerts"]["score_threshold"]
    print(f"\nDone in {time.time() - t0:.0f}s\n")
    print(" threshold | precision | recall |  F1  | false alarms | missed thefts")
    print("-----------+-----------+--------+------+--------------+--------------")
    for r in rows:
        mark = " <- best" if r is b else (" <- current" if r["threshold"] == current else "")
        print(f" {r['threshold']:>9.0f} | {r['precision']:>8.0%} | {r['recall']:>5.0%} | "
              f"{r['f1']:.2f} | {r['fp']:>12} | {r['fn']:>13}{mark}")

    counts = rule_counts(results)
    print("\nRules fired (number of times):")
    for rule in sorted(set(counts["normal"]) | set(counts["theft"])):
        print(f"  {rule:<14} in normal videos: {counts['normal'][rule]:>3}   "
              f"in theft videos: {counts['theft'][rule]:>3}")
    print(f"\nSuggestion: score_threshold: {b['threshold']:.0f}  "
          f"(precision {b['precision']:.0%}, recall {b['recall']:.0%})")
    print("A rule that fires a lot in normal videos causes false alarms: lower its score or tune it.")

    with open(os.path.join(args.out, "eval_results.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["video", "label", "max_score", "seconds", "rules"])
        for r in results:
            w.writerow([r["video"], r["label"], r["max_score"], r["seconds"], " ".join(r["rules"])])
    with open(os.path.join(args.out, "eval_report.json"), "w", encoding="utf-8") as f:
        json.dump({"config": args.config, "camera": cam["name"], "demo": args.demo,
                   "thresholds": rows, "best": b, "videos": results}, f, indent=2)
    print(f"Saved {args.out}/eval_results.csv and eval_report.json")


if __name__ == "__main__":
    main()
