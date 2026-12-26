import json
import sys
import threading
import time
import types
import urllib.error
import urllib.request

import numpy as np
import pytest

from aquawatch.distress import Observation, Status
from aquawatch.live import NewestFrame, PiCamera, Screen
from aquawatch.run import watch


@pytest.fixture
def screen():
    s = Screen(port=0, host="127.0.0.1")
    yield s
    s.close()


def call(screen, path, method="GET", code=None):
    url = f"http://127.0.0.1:{screen.port}/{code or screen.code}/{path}"
    with urllib.request.urlopen(urllib.request.Request(url, method=method), timeout=5) as reply:
        return reply.read()


def test_slow_detector_gets_the_newest_frame():
    class Camera:
        n = 0

        def read(self):
            time.sleep(0.01)
            self.n += 1
            return self.n <= 60, np.full((2, 2), self.n, np.uint8)

    camera, got = Camera(), []
    source = NewestFrame(camera)
    while True:
        ok, frame = source.read()
        if not ok:
            break
        got.append((int(frame[0, 0]), camera.n))
        time.sleep(0.1)
    assert len(got) < 15 and got == sorted(got)
    assert all(newest - mine <= 2 for mine, newest in got)


def test_camera_that_hangs_ends_instead_of_blocking():
    class Stuck:
        def read(self):
            threading.Event().wait()

    ok, _ = NewestFrame(Stuck(), timeout_s=0.1).read()
    assert not ok


def test_screen_reports_alarms_and_takes_answers(screen):
    assert json.loads(call(screen, "state"))["picture_age_s"] is None
    screen.show(np.zeros((720, 1280, 3), np.uint8), [Status(4, "alarm", "motionless", 12.3, (0, 0, 1, 1))])
    state = json.loads(call(screen, "state"))
    assert state["people"] == [{"person": 4, "state": "alarm", "reason": "motionless", "seconds": 12}]
    call(screen, "safe/4", "POST")
    assert screen.take_answers() == [(4, "safe")] and screen.take_answers() == []


def test_screen_refuses_a_wrong_code(screen):
    for path, method in (("", "GET"), ("state", "GET"), ("video", "GET"), ("safe/4", "POST")):
        with pytest.raises(urllib.error.HTTPError):
            call(screen, path, method, code="guess")
    assert screen.take_answers() == []


class Scripted:
    """Stands in for the operator: says "safe" at the first alarm."""

    def __init__(self):
        self.pending, self.states = [], []

    def show(self, _, statuses):
        self.states.append(statuses[0].state)
        if statuses[0].state == "alarm" and self.states.count("alarm") == 1:
            self.pending.append((statuses[0].track_id, "safe"))

    def take_answers(self):
        pending, self.pending = self.pending, []
        return pending


def test_safe_answer_clears_the_alarm_and_a_new_one_can_follow():
    class Still:
        left = 400

        def get(self, _):
            return 10.0

        def read(self):
            self.left -= 1
            return self.left >= 0, np.zeros((720, 1280, 3), np.uint8)

    screen, alarms, answers = Scripted(), [], []
    watch(Still(), lambda _: [Observation(7, (600, 300, 660, 360))], alarms.append,
          screen=screen, on_answer=answers.append)
    first = screen.states.index("alarm")
    assert screen.states[first + 1] == "ok"
    assert [a["answer"] for a in answers] == ["safe"]
    assert len(alarms) == 2


def test_pi_camera_zoom_uses_the_middle_of_the_sensor(monkeypatch):
    class Fake:
        camera_controls = {"AfMode": (0, 2, 0)}
        camera_properties = {"ScalerCropMaximum": (0, 0, 4608, 2592)}

        def create_video_configuration(self, **kwargs):
            return kwargs

        def configure(self, config):
            self.config = config

        def set_controls(self, controls):
            self.controls = controls

        def start(self):
            pass

    monkeypatch.setitem(sys.modules, "picamera2", types.SimpleNamespace(Picamera2=Fake))
    camera = PiCamera(zoom=2).camera
    assert camera.controls["ScalerCrop"] == (1152, 648, 2304, 1296)
    assert camera.config["sensor"]["output_size"] == (2304, 1296)
    assert "ScalerCrop" not in PiCamera().camera.controls
