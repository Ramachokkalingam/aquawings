"""Watch a video or camera and report people who may be drowning.

    python -m aquawatch.run --weights yolo26n.pt --source pool.mp4 --save out.mp4

    python -m aquawatch.run --weights best_ncnn_model --source picamera --screen 8000

It writes one JSON line per alarm. With --screen it also shows the live picture and the
alarms on a web page, where the operator marks each person as safe or needing help. It never drops the lifebuoy: a person has to
look at the alarm and decide.
"""

import argparse
import json
import time
from pathlib import Path

import cv2

from .camera import CameraMotion
from .distress import DistressMonitor, Settings
from .live import NewestFrame, PiCamera, Screen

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
          steady=False, screen=None, on_answer=None):
    """Process every frame. Returns (frames, processing seconds)."""
    if not live:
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
        for person, answer in screen.take_answers() if screen else ():
            if on_answer:
                on_answer({"time_s": round(now, 2), "person": person, "answer": answer})
            if answer == "safe":
                monitor.clear(person)
                alarmed.discard(person)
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
        if writer is not None or screen is not None:
            draw(frame, statuses)
        if writer is not None:
            writer.write(frame)
        if screen is not None:
            screen.show(frame, statuses)
    return frames, busy


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", required=True, help="YOLO .pt file or exported model folder")
    parser.add_argument("--source", required=True, help="video file, stream address, camera number or picamera")
    parser.add_argument("--save", help="write a marked-up video here")
    parser.add_argument("--alarms", default="alarms.jsonl", help="where to write alarms")
    parser.add_argument("--screen", type=int, metavar="PORT", help="show the alarm screen here")
    parser.add_argument("--flood", action="store_true",
                        help="river flood: raise an alarm for everyone seen, even if they move")
    parser.add_argument("--zoom", type=float, default=1.0, help="picamera only, 2 = twice as close")
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--steady", action="store_true", help="camera is fixed, skip drone motion")
    args = parser.parse_args()
    if args.zoom < 1:
        parser.error("--zoom must be 1 or more")

    from .detector import PersonTracker

    live = args.source == "picamera" or args.source.isdigit() or "://" in args.source
    if live and args.save:
        raise SystemExit("--save works with recorded videos only")
    fps = writer = None
    if args.source == "picamera":
        capture = PiCamera(zoom=args.zoom)
    else:
        capture = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
        if not capture.isOpened():
            raise SystemExit(f"Could not open {args.source}")
    if live:
        capture = NewestFrame(capture)
    else:
        fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    if args.save:
        size = (int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    screen = Screen(args.screen) if args.screen else None
    if screen:
        print(f"Alarm screen: http://<this computer's address>:{screen.port}/{screen.code}/", flush=True)

    Path(args.alarms).parent.mkdir(parents=True, exist_ok=True)
    answers_path = Path(args.alarms).with_suffix(".answers.jsonl")
    with open(args.alarms, "w") as log, open(answers_path, "w") as answers:
        def on_alarm(event):
            line = json.dumps(event)
            log.write(line + "\n")
            log.flush()
            print("ALARM", line, flush=True)

        def on_answer(event):
            answers.write(json.dumps(event) + "\n")
            answers.flush()
            print("OPERATOR", json.dumps(event), flush=True)

        frames, busy = watch(capture, PersonTracker(args.weights, args.confidence, args.image_size),
                             on_alarm, live=live, fps=fps, writer=writer, steady=args.steady,
                             screen=screen, on_answer=on_answer,
                             monitor=DistressMonitor(Settings(flood=args.flood)))
    if writer is not None:
        writer.release()
    if frames:
        print(f"{frames} frames, {frames / max(busy, 1e-9):.1f} frames per second")


if __name__ == "__main__":
    main()
