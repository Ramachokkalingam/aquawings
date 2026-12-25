"""Find and follow people with an Ultralytics YOLO model."""

from .distress import Observation

# Label names used by the public datasets, in lower case.
IN_WATER = {"person", "human", "swimmer", "swimming", "drowning"}
OUT_OF_WATER = {"person out of water"}


class PersonTracker:
    def __init__(self, weights, confidence=0.25, image_size=640):
        from ultralytics import YOLO      # slow import, so only when needed

        self.model = YOLO(weights, task="detect")
        self.confidence = confidence
        self.image_size = image_size
        self.wanted = None                # exported models only know labels after loading

    def __call__(self, frame):
        if self.wanted is None:
            labels = {i: name.lower() for i, name in self.model.names.items()}
            self.wanted = [i for i, n in labels.items() if n in IN_WATER | OUT_OF_WATER]
            if not self.wanted:
                raise ValueError(f"No person label in this model: {sorted(labels.values())}")
        result = self.model.track(frame, persist=True, verbose=False, conf=self.confidence,
                                  imgsz=self.image_size, classes=self.wanted,
                                  tracker="botsort.yaml")[0]
        if result.boxes is None or result.boxes.id is None:
            return []
        people = []
        for box, track_id, label in zip(result.boxes.xyxy.tolist(), result.boxes.id.int().tolist(),
                                        result.boxes.cls.int().tolist()):
            name = result.names[label].lower()
            people.append(Observation(track_id, tuple(box), in_water=name not in OUT_OF_WATER,
                                      looks_drowning=name == "drowning"))
        return people
