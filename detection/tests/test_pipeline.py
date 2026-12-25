import csv
import io

import cv2
import numpy as np
import pytest

from aquawatch.camera import CameraMotion
from aquawatch.distress import Observation
from aquawatch.evaluate import score
from aquawatch.run import watch
from training.resplit import resplit, source_of


def texture(width=1600, height=900):
    noise = np.random.default_rng(0).integers(0, 255, (height // 8, width // 8, 3), np.uint8)
    return cv2.resize(noise, (width, height), interpolation=cv2.INTER_CUBIC)


def test_camera_motion_is_recovered():
    ground, camera = texture(), CameraMotion()
    camera.update(ground[100:820, 100:1380])
    matrix = camera.update(ground[106:826, 90:1370])     # view moves 10 left, 6 down
    assert matrix[:, 2] == pytest.approx([10, -6], abs=0.5)


def test_camera_motion_gives_up_on_blank_water():
    camera, blank = CameraMotion(), np.full((720, 1280, 3), 120, np.uint8)
    camera.update(blank)
    assert np.allclose(camera.update(blank), [[1, 0, 0], [0, 1, 0]])


class FakeCapture:
    """A drifting drone view over one struggling person."""

    def __init__(self, frames):
        self.frames, self.i, self.ground = frames, 0, texture()

    def get(self, _):
        return 10.0

    def read(self):
        if self.i >= self.frames:
            return False, None
        self.offset = self.i
        view = self.ground[90:810, self.offset:self.offset + 1280].copy()
        self.i += 1
        return True, view


def test_whole_pipeline_reports_one_alarm():
    capture, alarms = FakeCapture(200), []

    def find_people(_):
        cx, cy = 800 - capture.offset, 360 + 8 * np.sin(capture.i / 2)
        return [Observation(7, (cx - 30, cy - 30, cx + 30, cy + 30))]

    frames, _ = watch(capture, find_people, alarms.append)
    assert frames == 200
    assert [a["reason"] for a in alarms] == ["struggling"]
    assert alarms[0]["person"] == 7 and 0 < alarms[0]["x"] < 1


def test_score_counts_hits_and_false_alarms():
    truth = csv.DictReader(io.StringIO(
        "clip,duration_s,start_s,end_s\na,1800,30,60\na,1800,100,130\nb,1800,,\n"))
    result = score(truth, {"a": [{"time_s": 40}, {"time_s": 44}], "b": [{"time_s": 5}]})
    assert result["drownings"] == 2 and result["caught"] == 1
    assert result["caught_percent"] == 50.0
    assert result["average_seconds_to_alarm"] == 10.0
    assert result["false_alarms"] == 1 and result["false_alarms_per_hour"] == 1.0


def test_resplit_keeps_each_video_together(tmp_path):
    assert source_of("video40-1-_mp4-100_jpg.rf.00ba8b.jpg") == "video40-1-"
    assert source_of("e5_jpg.rf.7739d8.jpg") == "e5"
    for i in range(100):
        split = "train" if i % 5 else "valid"
        stem = f"clip{i // 10}_mp4-{i}_jpg.rf.{i:04x}"
        for kind, end in (("images", "jpg"), ("labels", "txt")):
            folder = tmp_path / split / kind
            folder.mkdir(parents=True, exist_ok=True)
            (folder / f"{stem}.{end}").write_text("0 .5 .5 .1 .1")
    assert resplit(tmp_path) == {"videos_or_photos": 10, "train": 80, "valid": 20}
    found = {s: {source_of(p.name) for p in (tmp_path / s / "images").glob("*")}
             for s in ("train", "valid")}
    assert not found["train"] & found["valid"]
    for s in ("train", "valid"):
        assert len(list((tmp_path / s / "labels").glob("*.txt"))) == \
            len(list((tmp_path / s / "images").glob("*.jpg")))
