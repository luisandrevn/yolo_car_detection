# YOLO Vehicle Detection, Segmentation & Tracking

[detect_cars.py](detect_cars.py) reads a street video, finds every car, bus and truck with a YOLO segmentation model, tracks each vehicle across frames, and writes three annotated videos in a single pass.

## Outputs

For an input called `street_video.MOV`, the script writes to `output/`:

| File | Contents |
|------|----------|
| `street_video_boxes.mp4` | Original video with a bounding box and an `ID <n> <class> <confidence>` label per vehicle |
| `street_video_mask.mp4` | Black-and-white video: white where any vehicle is, black elsewhere |
| `street_video_overlay.mp4` | Translucent per-vehicle colored masks with outlines and labels. A vehicle keeps the same color for as long as it is tracked |

## Setup

```powershell
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

`requirements.txt`: `ultralytics` (YOLO and the trackers), `opencv-python` (video I/O and drawing), `lap` (assignment solver the tracker needs). The model weights (`yolo11n-seg.pt`) are downloaded automatically if missing.

## Usage

```powershell
python detect_cars.py street_video.MOV
python detect_cars.py street_video.MOV --model yolo11s-seg.pt --imgsz 1280
python detect_cars.py street_video.MOV --max-frames 60 --show
```

| Option | Default | Meaning |
|--------|---------|---------|
| `video` | required | Input video file |
| `--model` | `yolo11n-seg.pt` | YOLO *segmentation* weights. Larger models (`s`, `m`, `l`) are more accurate but slower |
| `--imgsz` | `1280` | Inference resolution. Larger finds smaller/farther cars but is slower |
| `--conf` | `0.3` | Minimum confidence to keep a detection |
| `--tracker` | `bytetrack.yaml` | Tracking algorithm (`bytetrack.yaml` or `botsort.yaml`) |
| `--out-dir` | `output` | Output folder (created if missing) |
| `--out-width` | `1080` | Width of the written videos. Inference still uses the full-resolution frame |
| `--alpha` | `0.45` | Opacity of the colored masks in the overlay video |
| `--max-frames` | `0` | Stop after N frames (0 = whole video). Useful for quick tests |
| `--device` | auto | `cpu`, or a GPU index such as `0` |
| `--show` | off | Live preview window; press `q` to quit |

## How it works

1. **Setup.** Opens the video, reads the first frame to get the true size (rotation already applied), computes the output size (downscaled to `--out-width`, even dimensions for the mp4 codec) and opens three `VideoWriter`s.
2. **Per frame: detect, segment, track.** `model.track(...)` runs YOLO restricted to the COCO classes car (2), bus (5) and truck (7). It returns boxes, segmentation polygons and a tracker ID per vehicle. `persist=True` keeps tracker state between frames so IDs stay stable.
3. **Stable labels.** A vehicle's predicted class can flicker (car/truck). Each track ID counts its class predictions and is labelled with the majority class.
4. **Stable colors.** `color_for_id` maps the track ID to a hue by repeatedly adding the golden ratio (0.618...), so consecutive IDs get clearly different colors and the same ID always gets the same color.
5. **Drawing.**
   - *Boxes:* rectangles on a copy of the frame.
   - *Mask:* each polygon is filled white on a black single-channel image.
   - *Overlay:* polygons are filled with the track color on a copy, blended with the original at `--alpha`, then outlined at full opacity.
6. **Labels.** Drawn after downscaling to the output size so the text stays sharp and readable.
7. **Output and progress.** Frames are written to the three videos. Progress with fps and ETA is printed on frame 1 and every 10 frames. The loop ends at the end of the video, at `--max-frames`, or when `q` is pressed in the preview.
8. **Cleanup.** Releases the input and the writers (required to finalize the mp4 files).

## Code map

| Part of `detect_cars.py` | Purpose |
|--------------------------|---------|
| `VEHICLES` | COCO class ids to keep and their labels |
| `color_for_id()` | Deterministic BGR color per track ID |
| `parse_args()` | Command-line options |
| `main()` | Everything else: setup, the frame loop, drawing, writing, cleanup |

## Notes

- Untracked detections (no ID yet) are drawn in gray and labelled without an ID.
- Mask polygons with fewer than 3 points are skipped.
- OpenCV expects colors in BGR order, not RGB.
