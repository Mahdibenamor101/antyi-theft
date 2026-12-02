"""Run theft detection on one or more store cameras.

  python main.py                         # all cameras in config.yaml
  python main.py --camera aisle-1        # just one
  python main.py --source video.mp4      # override source of the (first) camera
"""
import argparse
import threading

import yaml

from theft_detector.pipeline import run_camera


def main():
    ap = argparse.ArgumentParser(description="Store theft detector")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--camera", help="run only this camera name")
    ap.add_argument("--source", help="override video source (file, webcam index, rtsp url)")
    ap.add_argument("--show", action="store_true", help="show live window")
    ap.add_argument("--demo", action="store_true",
                    help="test mode: whole image = shelf zone, live window, show what the rules see")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    cams = cfg["cameras"]
    if args.camera:
        cams = [c for c in cams if c["name"] == args.camera]
        if not cams:
            raise SystemExit(f"camera '{args.camera}' not in config")
    if args.source:
        cams = [dict(cams[0], source=args.source)]
    if args.show:
        cfg.setdefault("display", {})["show_window"] = True
    if args.demo:
        cams = [dict(cams[0], whole_frame=True)]
        cfg.setdefault("display", {}).update(show_window=True, debug=True)

    if len(cams) == 1:
        try:
            run_camera(cams[0], cfg)
        except KeyboardInterrupt:
            print("Stopped.")
        return
    stop = threading.Event()
    threads = [threading.Thread(target=run_camera, args=(c, cfg, stop), daemon=True) for c in cams]
    for th in threads:
        th.start()
    try:
        for th in threads:
            th.join()
    except KeyboardInterrupt:
        stop.set()


if __name__ == "__main__":
    main()
