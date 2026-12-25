"""Fly the real ArduPilot Copter software in its simulator, with the settings file loaded.

    ARDUCOPTER=/path/to/arducopter python -m pytest tests/test_simulator.py      (3 minutes)

Download "arducopter" for Linux from firmware.ardupilot.org, folder Copter/stable. The
pilot's transmitter is pretended here. The dummy's place in the picture is calculated, so
this tests the flying and says nothing about the detector.
"""

import os
import subprocess
import threading
import time
from math import hypot
from pathlib import Path

import pytest
from pymavlink import mavutil

from aquawatch.distress import Status
from aquaflight.flight import Flight
from aquaflight.geometry import Camera, move, offset_between
from aquaflight.guide import Guide
from aquaflight.pixhawk import Pixhawk
from world import in_picture

ARDUCOPTER = os.environ.get("ARDUCOPTER")
pytestmark = pytest.mark.skipif(not ARDUCOPTER, reason="ARDUCOPTER is not set")
SETTINGS = Path(__file__).parents[1] / "pixhawk" / "aquawings.param"
HOME = (12.97, 77.59)
# What calibration would have set on a real drone.
SIMULATOR = ["SIM_BATT_VOLTAGE,16.4", "BATT_VOLT_PIN,13", "BATT_CURR_PIN,12", "BATT_VOLT_MULT,10.1",
             "INS_ACCOFFS_X,0.001", "INS_ACCOFFS_Y,0.001", "INS_ACCOFFS_Z,0.001",
             "INS_ACCSCAL_X,1.001", "INS_ACCSCAL_Y,1.001", "INS_ACCSCAL_Z,1.001",
             "INS_ACC2OFFS_X,0.001", "INS_ACC2OFFS_Y,0.001", "INS_ACC2OFFS_Z,0.001",
             "INS_ACC2SCAL_X,1.001", "INS_ACC2SCAL_Y,1.001", "INS_ACC2SCAL_Z,1.001",
             "COMPASS_OFS_X,5", "COMPASS_OFS_Y,13", "COMPASS_OFS_Z,-18",
             "COMPASS_OFS2_X,5", "COMPASS_OFS2_Y,13", "COMPASS_OFS2_Z,-18",
             "COMPASS_OFS3_X,5", "COMPASS_OFS3_Y,13", "COMPASS_OFS3_Z,-18"]
UP, MIDDLE, DOWN = 1000, 1500, 2000


class Pilot:
    """A transmitter: sends the sticks and switches 10 times a second."""

    def __init__(self, port):
        self.link = mavutil.mavlink_connection(f"tcp:127.0.0.1:{port}", source_system=255)
        self.link.wait_heartbeat(timeout=60)
        self.throttle, self.modes, self.drop, self.yaw = 1000, MIDDLE, UP, 1500
        self.servo_seen = set()
        self.servo, self.texts, self.mode, self.armed = None, [], None, False
        self.stopped = threading.Event()
        self.link.mav.request_data_stream_send(1, 1, mavutil.mavlink.MAV_DATA_STREAM_ALL, 10, 1)
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        while not self.stopped.wait(0.05):
            self.link.mav.rc_channels_override_send(1, 1, 1500, 1500, self.throttle, self.yaw,
                                                    self.modes, self.drop, 0, 0)
            while (m := self.link.recv_match(blocking=False)) is not None:
                kind = m.get_type()
                if kind == "SERVO_OUTPUT_RAW":
                    self.servo = m.servo9_raw
                    self.servo_seen.add(m.servo9_raw)
                elif kind == "STATUSTEXT":
                    self.texts.append(m.text)
                elif kind == "HEARTBEAT" and m.get_srcComponent() == 1:
                    self.mode, self.armed = m.custom_mode, bool(m.base_mode & 128)


class Demo:
    """The simulator, the pilot, our flight program and a dummy floating nearby."""

    def __init__(self, folder, instance):
        self.settings = [l for l in SETTINGS.read_text().splitlines() if not l.startswith("#")]
        (folder / "sim.param").write_text("\n".join(self.settings + SIMULATOR) + "\n")
        self.process = subprocess.Popen(
            [ARDUCOPTER, "--model", "quad", "--wipe", "--instance", str(instance),
             "--home", f"{HOME[0]},{HOME[1]},0,0", "--defaults", "sim.param"],
            cwd=folder, stdout=open(folder / "log.txt", "w"), stderr=subprocess.STDOUT)
        self.port = 5760 + 10 * instance
        self.pilot = self.flight = None
        self.dummy, self.distances, self.done = move(*HOME, 14, 4), [], threading.Event()

    def start(self):
        time.sleep(2)
        self.pilot = Pilot(self.port)

    def take_off(self):
        """The pilot arms and climbs by hand, in Loiter."""
        pilot = self.pilot
        self.flight = Flight(Pixhawk(f"tcp:127.0.0.1:{self.port + 3}"), Guide(Camera()), steer=True).start()
        threading.Thread(target=self._look, daemon=True).start()
        self.wait(lambda: self.flight.pixhawk.pose is not None, 90, "position")
        assert pilot.mode == 5

        def arm():
            pilot.link.mav.command_long_send(1, 1, 400, 0, 1, 0, 0, 0, 0, 0, 0)
            time.sleep(1)
            return pilot.armed
        self.wait(arm, 90, "arming")
        pilot.throttle = 1700
        self.wait(lambda: self.height > 7.5, 60, "climb")
        pilot.throttle = 1500
        time.sleep(3)

    def mark(self, dummy=None):
        """The operator presses "Needs help" for the dummy."""
        if dummy:
            self.dummy = dummy
            time.sleep(0.5)
        self.wait(lambda: 1 in self.flight.guide.places, 10, "dummy in view")
        self.flight.answer({"time_s": 0, "person": 1, "answer": "help"})

    def _look(self):
        flight, camera = self.flight, self.flight.guide.camera
        while not self.done.wait(0.1):
            pose = flight.pixhawk.pose
            if pose is None:
                continue
            north, east = offset_between(pose.lat, pose.lon, *self.dummy)
            self.distances.append((hypot(north, east), pose.height))
            spot = in_picture(camera, pose, north, east) if pose.height > 1 else None
            flight.see([] if spot is None else [Status(1, "alarm", "motionless", 12, (
                spot[0] * 1280 - 20, spot[1] * 720 - 20, spot[0] * 1280 + 20, spot[1] * 720 + 20))], 1280, 720)

    distance = property(lambda self: self.distances[-1][0])
    height = property(lambda self: self.distances[-1][1])

    def wait(self, check, seconds, what):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            if check():
                return
            time.sleep(0.05)
        pytest.fail(f"Timed out: {what}. {self.pilot.texts[-8:]}")

    def close(self):
        self.done.set()
        if self.flight:
            self.flight.close()
        if self.pilot:
            self.pilot.stopped.set()
            self.pilot.thread.join(2)
        self.process.kill()
        self.process.wait()


@pytest.fixture
def demo(tmp_path, request):
    # Each test has its own ports, so they can run side by side.
    demo = Demo(tmp_path, ["test_settings_file", "test_rescue", "test_failures"].index(request.node.name))
    try:
        demo.start()
        yield demo
    finally:
        demo.close()


def test_settings_file(demo):
    """Every setting in the file exists and holds the value we asked for."""
    link = mavutil.mavlink_connection(f"tcp:127.0.0.1:{demo.port + 2}", source_system=254)
    for line in demo.settings:
        name, wanted = line.split(",")
        found = None
        for _ in range(5):
            link.mav.param_request_read_send(1, 1, name.encode(), -1)
            found = link.recv_match(type="PARAM_VALUE", condition=f"PARAM_VALUE.param_id=='{name}'",
                                    blocking=True, timeout=2)
            if found:
                break
        assert found, f"{name} does not exist"
        assert found.param_value == pytest.approx(float(wanted), rel=1e-5), name
    link.close()


def test_rescue(demo):
    pilot = demo.pilot
    demo.take_off()
    demo.mark()
    before = demo.distance                     # marked, but still in Loiter: it must not move
    time.sleep(4)
    assert abs(demo.distance - before) < 1

    pilot.modes = UP
    demo.wait(lambda: demo.flight.guide.doing.startswith("in place"), 60, "arriving")
    time.sleep(5)
    assert demo.distance == pytest.approx(3, abs=0.7)
    assert demo.height == pytest.approx(4, abs=0.7)
    assert min(d for d, _ in demo.distances) > 2.2

    # The release servo never moved, not even during start-up, until the pilot's switch.
    assert pilot.servo_seen - {0} == {1100}
    pilot.drop = DOWN
    demo.wait(lambda: pilot.servo == 1900, 5, "release")
    pilot.drop = UP
    demo.wait(lambda: pilot.servo == 1100, 5, "hold again")


def test_failures(demo):
    demo.take_off()
    pilot, pixhawk = demo.pilot, demo.flight.pixhawk

    def ground_speed():
        m = pixhawk.link.messages["GLOBAL_POSITION_INT"]
        return hypot(m.vx, m.vy) / 100

    # The Pi dies on the way: the drone stops by itself.
    demo.mark(move(*HOME, 15, 0))
    pilot.modes = UP
    demo.wait(lambda: ground_speed() > 0.7, 15, "moving")
    demo.flight._sending = False               # no goodbye message
    demo.flight._stop.set()
    demo.flight._thread.join(2)
    time.sleep(4)
    pixhawk.poll()
    assert ground_speed() < 0.3 and pilot.mode == 4

    # The transmitter is lost: the drone goes home and keeps hold of the lifebuoy.
    pilot.throttle = 900
    demo.wait(lambda: pilot.mode == 6, 5, "return mode")
    demo.wait(lambda: not pilot.armed, 60, "landing at home")
    pixhawk.poll()
    home = offset_between(*HOME, pixhawk.pose.lat, pixhawk.pose.lon)
    assert hypot(*home) < 2 and pilot.servo_seen - {0} == {1100}
