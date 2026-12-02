"""Click on the first frame of a camera to define zone polygons.

  python draw_zones.py --source rtsp://... --zone shelf
Left-click = add point, Right-click / Enter = close polygon, n = next polygon, q = finish.
Prints YAML you can paste into config.yaml.
(Needs a desktop + `pip install opencv-python` (not -headless).)
"""
import argparse

import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--source", required=True)
ap.add_argument("--zone", default="shelf", help="shelf | checkout | exit")
args = ap.parse_args()

import os

if args.source.isdigit():
    cap = cv2.VideoCapture(int(args.source), cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY)
else:
    if "://" not in args.source and not os.path.isfile(args.source):
        raise SystemExit(f"Video file not found: {os.path.abspath(args.source)}")
    cap = cv2.VideoCapture(args.source)
ok, frame = cap.read()
cap.release()
if not ok:
    raise SystemExit(f"Cannot read a frame from {args.source}")
cv2.imwrite("zone_reference.jpg", frame)

polys, cur = [], []


def on_mouse(event, x, y, *_):
    if event == cv2.EVENT_LBUTTONDOWN:
        cur.append([x, y])
    elif event == cv2.EVENT_RBUTTONDOWN and len(cur) >= 3:
        polys.append(cur.copy()); cur.clear()


cv2.namedWindow("zones"); cv2.setMouseCallback("zones", on_mouse)
while True:
    img = frame.copy()
    for p in polys:
        cv2.polylines(img, [np.array(p)], True, (0, 255, 0), 2)
    if cur:
        cv2.polylines(img, [np.array(cur)], False, (0, 200, 255), 2)
    cv2.imshow("zones", img)
    k = cv2.waitKey(20) & 0xFF
    if k in (13, ord("n")) and len(cur) >= 3:
        polys.append(cur.copy()); cur.clear()
    elif k == ord("q"):
        break
cv2.destroyAllWindows()
print(f"      {args.zone}:")
for p in polys:
    print(f"        - {p}")
