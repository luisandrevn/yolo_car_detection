"""Vehicle detection, segmentation and tracking on a video with YOLO + OpenCV.

Produces three videos from one pass over the input:
  *_boxes.mp4    stage 1: bounding boxes labelled car / bus / truck
  *_mask.mp4     stage 2: binary mask, white where vehicles are, black elsewhere
  *_overlay.mp4  stage 3+4: per-vehicle colored masks over the original, with
                 tracker IDs so each vehicle keeps the same color across frames

Usage:
  python detect_cars.py street_video.MOV
  python detect_cars.py street_video.MOV --model yolo11s-seg.pt --imgsz 1280
  python detect_cars.py street_video.MOV --max-frames 60 --show
"""
# ---------------------------------------------------------------- imports
import argparse   # command-line option parsing
import colorsys   # HSV -> RGB conversion (used to generate distinct colors)
import time       # wall-clock timing for the fps / ETA progress output
from collections import Counter, defaultdict  # per-track class voting
from pathlib import Path  # OS-independent file paths

import cv2                       # OpenCV: video I/O and drawing
import numpy as np               # arrays (masks, polygon coordinates)
from ultralytics import YOLO     # YOLO model + built-in object tracking

# COCO dataset class ids we care about -> human-readable label.
# Everything else the model can detect (people, bikes, ...) is ignored.
VEHICLES = {2: "car", 5: "bus", 7: "truck"}


def color_for_id(track_id: int) -> tuple:
    """Deterministic, well-separated BGR color per track ID (golden-ratio hue walk)."""
    # Multiplying by the golden-ratio conjugate and wrapping to [0, 1) spreads
    # consecutive IDs evenly around the hue wheel, so neighbouring IDs get very
    # different colors, and the same ID always gets the same color.
    hue = (track_id * 0.618033988749895) % 1.0
    # High saturation + full brightness -> vivid colors that stand out on video.
    r, g, b = colorsys.hsv_to_rgb(hue, 0.85, 1.0)
    # OpenCV uses BGR channel order, so return (b, g, r) scaled to 0-255.
    return int(b * 255), int(g * 255), int(r * 255)


def parse_args():
    """Define and parse the command-line interface."""
    # RawDescriptionHelpFormatter keeps the module docstring's layout in --help.
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("video", help="input video (.MOV, .mp4, ...)")
    p.add_argument("--model", default="yolo11n-seg.pt", help="YOLO segmentation weights")
    p.add_argument("--imgsz", type=int, default=1280, help="inference size (larger = finds small/far cars)")
    p.add_argument("--conf", type=float, default=0.3, help="confidence threshold")
    p.add_argument("--tracker", default="bytetrack.yaml", help="bytetrack.yaml or botsort.yaml")
    p.add_argument("--out-dir", default="output", help="where to write results")
    p.add_argument("--out-width", type=int, default=1080, help="width of written videos (inference stays full-res)")
    p.add_argument("--alpha", type=float, default=0.45, help="mask opacity in the overlay")
    p.add_argument("--max-frames", type=int, default=0, help="stop after N frames (0 = all)")
    p.add_argument("--device", default=None, help="e.g. cpu, 0 (default: auto)")
    p.add_argument("--show", action="store_true", help="live preview window (q to quit)")
    return p.parse_args()


def main():
    args = parse_args()

    # ------------------------------------------------------- open the input
    src = Path(args.video)
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise SystemExit(f"Cannot open {src}")

    # Some containers report fps as 0, so fall back to 30.
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    # Frame count is only used for progress/ETA output (can be 0/unknown).
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if args.max_frames:
        # Cap the expected total at the user's frame limit.
        total = min(total, args.max_frames) if total else args.max_frames

    # Read the first frame now to learn the true frame size. Reading a real
    # frame (rather than CAP_PROP_FRAME_WIDTH/HEIGHT) gives the size after
    # OpenCV applies any rotation metadata, e.g. portrait phone videos.
    ok, first = cap.read()
    if not ok:
        raise SystemExit("Video has no frames")
    h, w = first.shape[:2]

    # Output videos are downscaled to --out-width (never upscaled: max 1.0).
    # Inference itself still runs on the full-resolution frame.
    scale = min(1.0, args.out_width / w)
    # Round to the nearest even number: the mp4 codec requires even dimensions.
    out_size = (int(round(w * scale)) // 2 * 2, int(round(h * scale)) // 2 * 2)

    # ------------------------------------------------- create the output files
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # MPEG-4 codec
    # One writer per output video: <input name>_boxes.mp4, _mask.mp4, _overlay.mp4
    writers = {
        name: cv2.VideoWriter(str(out_dir / f"{src.stem}_{name}.mp4"), fourcc, fps, out_size)
        for name in ("boxes", "mask", "overlay")
    }

    # ------------------------------------------------------------ model setup
    model = YOLO(args.model)  # downloads the weights on first use if missing
    # Per-track vote counts of the predicted class. A vehicle's class can flicker
    # between frames (car <-> truck); we label it with its most frequent class.
    class_votes = defaultdict(Counter)

    def small(img):
        """Resize a full-resolution frame to the output size (no-op if scale == 1)."""
        # INTER_AREA is the best interpolation for shrinking images.
        return cv2.resize(img, out_size, interpolation=cv2.INTER_AREA) if scale < 1 else img

    # ------------------------------------------------------------- main loop
    t0 = time.time()
    n = 0              # frames processed so far
    frame = first      # start with the frame we already read above
    while True:
        # Detect + segment + track in one call. persist=True keeps tracker state
        # between calls so IDs stay consistent from frame to frame.
        # classes= restricts detection to vehicles; [0] takes the single result.
        res = model.track(
            frame, persist=True, classes=list(VEHICLES), conf=args.conf, imgsz=args.imgsz,
            tracker=args.tracker, device=args.device, verbose=False,
        )[0]

        # Fresh canvases for this frame (all at full resolution).
        boxes_img = frame.copy()           # stage 1: frame + boxes
        overlay = frame.copy()             # stage 3: colored mask fill (blended later)
        mask_img = np.zeros((h, w), np.uint8)  # stage 2: black single-channel mask
        outlines = []   # (polygon, color) pairs to draw crisp contours
        labels = []     # (text, x, y, color) tuples drawn after downscaling

        if res.boxes is not None and len(res.boxes):
            # Track IDs are None when the tracker hasn't confirmed a track yet.
            ids = res.boxes.id.int().tolist() if res.boxes.id is not None else [None] * len(res.boxes)
            clss = res.boxes.cls.int().tolist()    # class id per detection
            confs = res.boxes.conf.tolist()        # confidence per detection
            xyxy = res.boxes.xyxy.cpu().numpy().astype(int)  # corner coords (x1,y1,x2,y2)
            # Segmentation polygons in pixel coordinates, one per detection.
            # If the model produced no masks, use empty placeholders.
            polys = res.masks.xy if res.masks is not None else [np.empty((0, 2))] * len(clss)

            # Handle each detected vehicle.
            for tid, cls, conf, (x1, y1, x2, y2), poly in zip(ids, clss, confs, xyxy, polys):
                if tid is not None:
                    class_votes[tid][cls] += 1
                    cls = class_votes[tid].most_common(1)[0][0]  # majority class over the track
                # Color from the track ID; untracked detections are drawn gray.
                color = color_for_id(tid) if tid is not None else (200, 200, 200)
                name = VEHICLES[cls]
                text = f"ID {tid} {name} {conf:.2f}" if tid is not None else f"{name} {conf:.2f}"

                # Stage 1: bounding box (thickness 4 because the frame is big).
                cv2.rectangle(boxes_img, (x1, y1), (x2, y2), color, 4)
                labels.append((text, x1, y1, color))  # text is drawn later

                # A polygon needs at least 3 points to be a valid shape.
                if len(poly) >= 3:
                    pts = poly.astype(np.int32)
                    cv2.fillPoly(mask_img, [pts], 255)   # stage 2: white silhouette
                    cv2.fillPoly(overlay, [pts], color)  # stage 3: solid color fill
                    outlines.append((pts, color))

        # stage 3 / 4 composite: translucent fill, crisp outline, labels
        # Blend the filled-color layer with the original frame at --alpha opacity...
        out_overlay = cv2.addWeighted(overlay, args.alpha, frame, 1 - args.alpha, 0)
        # ...then draw fully opaque anti-aliased outlines on top.
        for pts, color in outlines:
            cv2.polylines(out_overlay, [pts], True, color, 3, cv2.LINE_AA)

        # render at output size so text stays legible after downscaling
        boxes_s, over_s = small(boxes_img), small(out_overlay)
        for target in (boxes_s, over_s):
            for text, x1, y1, color in labels:
                # Map the box's top-left corner into the downscaled image.
                tx, ty = int(x1 * scale), int(y1 * scale)
                # Measure the text so the background tag fits it exactly.
                (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                ty = max(ty, th + base + 2)  # keep the tag inside the top edge
                # Filled colored tag behind the text...
                cv2.rectangle(target, (tx, ty - th - base - 2), (tx + tw + 4, ty + 2), color, -1)
                # ...and black text on top for contrast.
                cv2.putText(target, text, (tx + 2, ty - base), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)

        # Write this frame to each output video. The mask is converted from
        # 1 channel to 3 because VideoWriter expects color frames.
        writers["boxes"].write(boxes_s)
        writers["mask"].write(small(cv2.cvtColor(mask_img, cv2.COLOR_GRAY2BGR)))
        writers["overlay"].write(over_s)

        # Progress report on the first frame and then every 10 frames.
        n += 1
        if n % 10 == 0 or n == 1:
            el = time.time() - t0  # elapsed seconds
            # ETA = remaining frames / current processing speed (0 if total unknown).
            print(f"frame {n}/{total or '?'}  {n / el:.2f} fps  eta {((total - n) / (n / el)) if total else 0:.0f}s", flush=True)
        # Optional live preview; pressing q stops early.
        if args.show:
            cv2.imshow("overlay", over_s)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        # Stop once the --max-frames limit is reached.
        if args.max_frames and n >= args.max_frames:
            break
        # Fetch the next frame; read() fails at the end of the video.
        ok, frame = cap.read()
        if not ok:
            break

    # ---------------------------------------------------------------- cleanup
    # Release the input and finalize the output files (writers must be released
    # or the mp4 files may be unplayable).
    cap.release()
    for wr in writers.values():
        wr.release()
    cv2.destroyAllWindows()
    print(f"Done: {n} frames in {time.time() - t0:.0f}s -> {out_dir.resolve()}")


# Run main() only when executed as a script, not when imported as a module.
if __name__ == "__main__":
    main()
