"""Watch a video or camera and report people who may be drowning.

    python -m aquawatch.run --weights yolo26n.pt --source pool.mp4 --save out.mp4

It writes one JSON line per alarm. It never drops the lifebuoy: a person has to
look at the alarm and decide.
"""

import argparse
import json
import time
from pathlib import Path

import cv2

from .camera import CameraMotion
from .distress import DistressMonitor

COLOURS = {"ok": (80, 200, 80), "watch": (0, 190, 255), "alarm": (40, 40, 255)}


def draw(frame, statuses):
    for s in statuses:
        x1, y1, x2, y2 = (int(v) for v in s.box)
        colour = COLOURS[s.state]
        cv2.rectangle(frame, (x1, y1), (x2, y2), colour, 3 if s.state == "alarm" else 2)
        text = f"#{s.track_id} {s.state}" + (f": {s.reason} {s.seconds:.0f}s" if s.reason else "")
        cv2.putText(frame, text, (x1, max(18, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2)
    return frame


def watch(capture, find_people, on_alarm, live=False, fps=None, writer=None, monitor=None,
          steady=False):
    """Process every frame. Returns (frames, processing seconds)."""
    fps = fps or capture.get(cv2.CAP_PROP_FPS) or 30.0
    monitor = monitor or DistressMonitor()
    camera = CameraMotion()
    alarmed, boxes, frames, busy = set(), [], 0, 0.0
    started = time.monotonic()
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        begin = time.monotonic()
        # Recorded video uses its own clock, so a slow computer gives the same answer.
        now = begin - started if live else frames / fps
        height, width = frame.shape[:2]
        if not steady:
            monitor.move_camera(camera.update(frame, boxes))
        people = find_people(frame)
        boxes = [p.box for p in people]
        statuses = monitor.update(now, people, (width, height))
        active = {s.track_id for s in statuses if s.state == "alarm"}
        for s in statuses:
            if s.state == "alarm" and s.track_id not in alarmed:
                x1, y1, x2, y2 = s.box
                on_alarm({"time_s": round(now, 2), "person": s.track_id, "reason": s.reason,
                          "x": round((x1 + x2) / 2 / width, 4),
                          "y": round((y1 + y2) / 2 / height, 4)})
        alarmed = active
        busy += time.monotonic() - begin
        frames += 1
        if writer is not None:
            writer.write(draw(frame, statuses))
    return frames, busy


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", required=True, help="YOLO .pt file or exported model folder")
    parser.add_argument("--source", required=True, help="video file, stream address or camera number")
    parser.add_argument("--save", help="write a marked-up video here")
    parser.add_argument("--alarms", default="alarms.jsonl", help="where to write alarms")
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--steady", action="store_true", help="camera is fixed, skip drone motion")
    args = parser.parse_args()

    from .detector import PersonTracker

    live = args.source.isdigit() or "://" in args.source
    capture = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
    if not capture.isOpened():
        raise SystemExit(f"Could not open {args.source}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    writer = None
    if args.save:
        size = (int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)

    Path(args.alarms).parent.mkdir(parents=True, exist_ok=True)
    with open(args.alarms, "w") as log:
        def on_alarm(event):
            line = json.dumps(event)
            log.write(line + "\n")
            log.flush()
            print("ALARM", line, flush=True)

        frames, busy = watch(capture, PersonTracker(args.weights, args.confidence, args.image_size),
                             on_alarm, live=live, fps=fps, writer=writer, steady=args.steady)
    if writer is not None:
        writer.release()
    if frames:
        print(f"{frames} frames, {frames / max(busy, 1e-9):.1f} frames per second")


if __name__ == "__main__":
    main()
