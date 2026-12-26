"""Find and follow people with an Ultralytics YOLO model."""

import tempfile
from pathlib import Path

import yaml

from .distress import Observation

# Label names used by the public datasets, in lower case.
IN_WATER = {"person", "human", "swimmer", "swimming", "drowning"}
OUT_OF_WATER = {"person out of water"}


def tracker_settings(confidence):
    """BoT-SORT settings file. A new person needs `confidence`, one already followed only 0.1.

    Splashing makes the model less sure for a moment. Without this the person is dropped.
    """
    from ultralytics.utils import ROOT

    settings = yaml.safe_load((ROOT / "cfg/trackers/botsort.yaml").read_text())
    low = min(0.1, confidence)
    settings.update(track_high_thresh=confidence, new_track_thresh=confidence, track_low_thresh=low)
    path = Path(tempfile.mkdtemp()) / "botsort.yaml"
    path.write_text(yaml.safe_dump(settings))
    return str(path), low


def without_repeats(boxes, scores):
    """Which boxes to keep when several cover the same person, or one covers two people."""
    def inside(a, b):
        """How much of the smaller of two boxes lies in the other."""
        w = min(a[2], b[2]) - max(a[0], b[0])
        h = min(a[3], b[3]) - max(a[1], b[1])
        smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
        return max(0, w) * max(0, h) / max(smaller, 1e-9)

    def size(i):
        return (boxes[i][2] - boxes[i][0]) * (boxes[i][3] - boxes[i][1])

    # Small boxes first, so two separate people win over one box drawn around both.
    keep = []
    for i in sorted(range(len(boxes)), key=size):
        held = [k for k in keep if inside(boxes[i], boxes[k]) > 0.7]
        if len(held) == 1 and scores[i] > scores[held[0]]:
            keep.remove(held[0])
            keep.append(i)
        elif not held:
            keep.append(i)
    return sorted(keep)


class PersonTracker:
    def __init__(self, weights, confidence=0.25, image_size=640):
        from ultralytics import YOLO      # slow import, so only when needed

        self.model = YOLO(weights, task="detect")
        self.confidence = confidence
        self.tracker, self.lowest = tracker_settings(confidence)
        self.image_size = image_size
        self.wanted = None                # exported models only know labels after loading

    def __call__(self, frame):
        if self.wanted is None:
            labels = {i: name.lower() for i, name in self.model.names.items()}
            self.wanted = [i for i, n in labels.items() if n in IN_WATER | OUT_OF_WATER]
            if not self.wanted:
                raise ValueError(f"No person label in this model: {sorted(labels.values())}")
        result = self.model.track(frame, persist=True, verbose=False, conf=self.lowest,
                                  imgsz=self.image_size, classes=self.wanted,
                                  tracker=self.tracker)[0]
        if result.boxes is None or result.boxes.id is None:
            return []
        boxes = result.boxes.xyxy.tolist()
        track_ids, labels = result.boxes.id.int().tolist(), result.boxes.cls.int().tolist()
        scores, people = result.boxes.conf.tolist(), []
        for i in without_repeats(boxes, scores):
            name = result.names[labels[i]].lower()
            people.append(Observation(track_ids[i], tuple(boxes[i]), in_water=name not in OUT_OF_WATER,
                                      looks_drowning=name == "drowning",
                                      sure=scores[i] >= self.confidence))
        return people
