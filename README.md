# Store Theft Detector

Watches store CCTV feeds, tracks each person with **YOLO pose estimation**, and raises an alert
when their **behavior** looks like shoplifting. It saves a snapshot, a short video clip, and a log entry.

```
camera (file / webcam / RTSP)
   └─> YOLOv8-pose + ByteTrack  ── person boxes, IDs, 17 body keypoints
         └─> BehaviorEngine (rules + zones) ── events, risk score per person
               └─> AlertManager ── snapshot .jpg, clip .mp4, alerts.jsonl, webhook
```

## What it detects

| Rule | How it works | Default score |
|---|---|---|
| `concealment` | Wrist reaches out toward the shelf, then within 5 s the hand stays **over the torso / waist** (pocket, jacket, waistband, bag) | 40 |
| `skip_checkout` | Person visited a **shelf** zone, then entered the **exit** zone without ever being in **checkout** | 50 |
| `loitering` | Stays in a shelf zone longer than 90 s | 15 |
| `scanning` | Repeated left/right head turns while at the shelf (checking if watched) | 15 |

Scores add up per person. When a person's score reaches **`score_threshold` (60)** an alert fires.
Example: concealment (40) + leaving without paying (50) = 90 → alert.
All values are configurable in `config.yaml`.

## Setup

```bash
pip install -r requirements.txt
```

The model (`yolov8n-pose.pt`) downloads automatically on first run. With an NVIDIA GPU set `device: "0"`.

## Configure your cameras

1. Edit `config.yaml` → `cameras:` — one entry per camera with its `source`
   (video file, `0` for webcam, or `rtsp://user:pass@192.168.1.20:554/stream1` for IP cameras).
2. Draw the zones for each camera (needs a desktop):
   ```bash
   python draw_zones.py --source rtsp://... --zone shelf
   ```
   Left-click to add points, right-click to close a polygon, `q` to finish. Paste the printed YAML into the config.
   Repeat for `checkout` and `exit`. Zones are tested at the person's **feet**, so draw them on the floor.

## Run

```bash
python main.py                    # all cameras from config.yaml (one thread each)
python main.py --camera aisle-1   # a single camera
python main.py --source test.mp4  # quick test on a recorded video
python main.py --show             # live window (press q to quit)
```

### Quick test with a webcam: `--demo`

```bash
python main.py --source 0 --demo
```
Demo mode makes the **whole image a shelf zone** (no zones to draw) and writes on each person what the rules see:
`in shelf`, `hips visible`, `reached`, `hand on body n/6`. To trigger `concealment`:
stand back so your **hips are visible**, stretch one arm far to the side (`reached: YES`),
then hold that hand on your belly / pocket for about a second (`hand on body` reaches 6/6) → risk +40.

Output (in `output/`):
- `alerts.jsonl` — one JSON line per alert (camera, person ID, score, list of events)
- `<camera>/<time>_id<N>.jpg` and `.mp4` — snapshot and the 8 seconds before the alert
- `<camera>_annotated.mp4` — full video with zones, skeletons, and risk scores drawn

Set `alerts.webhook_url` to POST alerts to your backend, Slack, Telegram bot, etc.

## Tests

```bash
python -m pytest -q
```
The rules are tested with synthetic poses (normal shopper, hanging arms, reach→pocket, leaving without paying, …).

## Review alerts (staff)

```bash
python review_server.py
```
Opens a page in the browser (http://localhost:8000) listing every alert with its photo and video.
Staff click **Vrai vol** (real theft) or **Fausse alerte** (false alarm). Labels are saved in `output/labels.json`
and the page shows the current precision. Use `--host 0.0.0.0` to open it from other PCs on the store network.

## Measure reliability

1. Put videos in `dataset/normal/` (honest shoppers) and `dataset/theft/` (thefts, real or acted).
   Reviewed alerts can be added automatically:
   ```bash
   python review_server.py --export dataset
   ```
2. Run the evaluation (with the zones of the camera that filmed the videos, or `--demo` for webcam tests):
   ```bash
   python evaluate.py --dataset dataset --camera aisle-1
   ```
3. Read the table: for each alert threshold you get **precision** (alerts that were real thefts),
   **recall** (thefts that were detected), false alarms and missed thefts, plus which rules fire in normal videos.
   Put the suggested `score_threshold` in `config.yaml`, tune the rules that cause false alarms, and run again.

Results are saved in `eval_output/eval_results.csv` and `eval_report.json`.

## Important limitations — read before deploying

- **This is a decision-support tool, not proof.** Rules are heuristics. Scratching your stomach after
  reaching for a product looks like concealment. A human must always review the clip before acting.
- **Tune on your own footage.** Camera angle matters a lot. High, angled cameras looking down at the aisle work
  best. Record a few hours of normal shopping, run the detector, and adjust the thresholds until false alarms are rare.
- **Track IDs can switch** when people overlap or leave the frame. Then the person's score restarts.
  For multi-camera tracking you would need person re-identification (ReID).
- **Legal and privacy:** check your local laws on CCTV and video analytics (in the EU, GDPR applies).
  Put up signs, limit retention of clips, and never use this to profile people by appearance.
  The system only looks at movements and zones, not at who the person is.

## Next steps to improve accuracy

1. **Collect and label clips** from your store (normal vs. theft) and fine-tune.
2. **Action recognition model** — feed the keypoint sequences per person into a small classifier
   (LSTM / ST-GCN / X3D on video clips) trained on your labels, replacing or supporting the rules.
3. **Product detection** — train YOLO on your products to see "item in hand → item disappeared".
4. **Dashboard** — web page listing alerts with video playback for staff to confirm or dismiss
   (the confirmations become training data).
