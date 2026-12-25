import json
import socket
import time
import types
import urllib.request

import numpy as np
import pytest
from pymavlink import mavutil

from aquawatch.distress import Status
from aquaflight.flight import Flight, FlightScreen
from aquaflight.geometry import Camera, Pose
from aquaflight.guide import Guide
from aquaflight.pixhawk import GUIDED, Pixhawk
from world import in_picture

mavlink = mavutil.mavlink
POSE = Pose(12.97, 77.59, 8.0, 0, 0, 0)


def person(camera=Camera(), number=1, reason="motionless"):
    x, y = in_picture(camera, POSE, 10, 0)
    return Status(number, "alarm", reason, 12, (x * 1280 - 20, y * 720 - 20, x * 1280 + 20, y * 720 + 20))


@pytest.fixture
def pixhawk():
    sent = []
    return types.SimpleNamespace(pose=POSE, handed_over=True, armed=True, mode_name="Guided",
                                 battery_v=16.0, poll=lambda: None, fly=sent.append, sent=sent)


def answer(flight, kind, number=1):
    flight.answer({"time_s": 1, "person": number, "answer": kind})


def test_steers_only_with_every_yes(pixhawk):
    for steer, handed_over, confirmed in [(0, 1, 1), (1, 0, 1), (1, 1, 0), (1, 1, 1)]:
        pixhawk.sent.clear()
        pixhawk.handed_over = bool(handed_over)
        flight = Flight(pixhawk, Guide(Camera()), steer=bool(steer))
        flight.see([person()], 1280, 720)
        if confirmed:
            answer(flight, "help")
        flight.tick()
        assert bool(pixhawk.sent) == bool(steer and handed_over and confirmed)


def test_marking_safe_stops_the_drone_once(pixhawk):
    flight = Flight(pixhawk, Guide(Camera()), steer=True)
    flight.see([person()], 1280, 720)
    answer(flight, "help")
    flight.tick()
    assert pixhawk.sent[-1].north > 0
    answer(flight, "safe")
    flight.tick()
    flight.tick()
    assert len(pixhawk.sent) == 2 and pixhawk.sent[-1].north == 0


def test_a_vanished_person_is_not_seen(pixhawk):
    flight = Flight(pixhawk, Guide(Camera()), steer=True)
    flight.see([person(reason="vanished")], 1280, 720)
    answer(flight, "help")
    flight.tick()
    assert not pixhawk.sent and "Fly by hand" in flight.state()["doing"]


def test_alarm_carries_the_position(pixhawk, tmp_path):
    with open(tmp_path / "log", "w") as log:
        x, y = in_picture(Camera(), POSE, 10, 0)
        Flight(pixhawk, Guide(Camera()), log=log).alarm({"person": 1, "x": x, "y": y})
    line = json.loads((tmp_path / "log").read_text())
    assert line["lat"] == pytest.approx(12.97 + 10 / 111319.5, abs=1e-6)
    assert line["map"].endswith("?q=12.9700898,77.5900000")


def test_screen_shows_the_drone(pixhawk):
    screen = FlightScreen(0, Flight(pixhawk, Guide(Camera()), steer=True), host="127.0.0.1")
    try:
        screen.show(np.zeros((720, 1280, 3), np.uint8), [person()])
        answer(screen.flight, "help")
        with urllib.request.urlopen(f"http://127.0.0.1:{screen.port}/{screen.code}/state", timeout=5) as reply:
            state = json.loads(reply.read())
        assert state["people"][0]["state"] == "alarm"
        assert state["drone"]["mode"] == "Guided" and "maps.google" in state["drone"]["person_map"]
    finally:
        screen.close()


@pytest.fixture
def wire():
    """A Pixhawk object and a pretend autopilot at the other end of the cable."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    ours = Pixhawk(f"udpin:127.0.0.1:{port}")
    theirs = mavutil.mavlink_connection(f"udpout:127.0.0.1:{port}", source_system=5, source_component=1)
    yield ours, theirs
    ours.link.close()
    theirs.close()


def beat(theirs, mode, armed, autopilot=mavlink.MAV_AUTOPILOT_ARDUPILOTMEGA):
    flags = mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED | (mavlink.MAV_MODE_FLAG_SAFETY_ARMED if armed else 0)
    theirs.mav.heartbeat_send(mavlink.MAV_TYPE_QUADROTOR, autopilot, flags, mode, 0)


def test_reads_the_pixhawk_and_notices_silence(wire, monkeypatch):
    ours, theirs = wire
    beat(theirs, GUIDED, True)
    theirs.mav.global_position_int_send(0, 129700000, 775900000, 0, 8000, 0, 0, 0, 0)
    theirs.mav.attitude_send(0, 0.1, -0.1, 1.5, 0, 0, 0)
    time.sleep(0.1)
    ours.poll()
    assert ours.handed_over and ours.pose.height == 8 and ours.pose.yaw == 1.5
    beat(theirs, 5, True)
    time.sleep(0.1)
    ours.poll()
    assert not ours.handed_over and ours.mode_name == "Loiter"
    later = time.monotonic() + 5
    monkeypatch.setattr(time, "monotonic", lambda: later)
    assert ours.pose is None and ours.mode_name == "no contact"


def test_refuses_px4(wire):
    ours, theirs = wire
    beat(theirs, 0, False, mavlink.MAV_AUTOPILOT_PX4)
    time.sleep(0.1)
    with pytest.raises(RuntimeError, match="not running ArduPilot"):
        ours.poll()


@pytest.mark.parametrize("extra, steer", [(["--zoom", "2"], False), (["--guide"], True)])
def test_the_program_runs_and_closes(pixhawk, tmp_path, monkeypatch, extra, steer):
    from aquaflight import run
    frames, flights = iter([np.zeros((720, 1280, 3), np.uint8)] * 3), []

    class Camera:
        def __init__(self, zoom):
            pass

        def read(self):
            frame = next(frames, None)
            return frame is not None, frame

    def flight(*args, **kwargs):
        flights.append(Flight(*args, **kwargs))
        return flights[-1]

    monkeypatch.setattr(run, "PiCamera", Camera)
    monkeypatch.setattr(run, "Pixhawk", lambda address, baud: pixhawk)
    monkeypatch.setattr(run, "Flight", flight)
    monkeypatch.setattr("aquawatch.detector.PersonTracker", lambda *args: lambda frame: [])
    monkeypatch.setattr("sys.argv", ["run", "--weights", "x", "--screen", "0",
                                     "--log", str(tmp_path / "log"), *extra])
    run.main()
    assert flights[0].steer == steer and not flights[0]._thread.is_alive()
