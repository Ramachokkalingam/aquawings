"""Talk to a Pixhawk running ArduPilot Copter, over a cable, using MAVLink.

The only things this ever sends are "I am here", "please send me your position" and
speeds. It never arms, takes off, changes mode, lands or moves a servo.
"""

import time

from pymavlink import mavutil

from .geometry import Pose

mavlink = mavutil.mavlink
GUIDED = 4                               # ArduPilot Copter's number for Guided mode
MODES = {0: "Stabilize", 2: "AltHold", 4: "Guided", 5: "Loiter", 6: "RTL", 9: "Land"}
SPEEDS_ONLY = 0b010111000111             # use the three speeds and the turn rate, ignore the rest
STALE_S = 1.0


class Pixhawk:
    def __init__(self, address, baud=115200):
        self.link = mavutil.mavlink_connection(address, baud=baud, source_system=1,
                                               source_component=mavlink.MAV_COMP_ID_ONBOARD_COMPUTER,
                                               autoreconnect=True)
        self.system = None
        self.mode, self.armed, self.battery_v = None, False, None
        self._position = self._attitude = None
        self._times = {}
        self._last_hello = self._last_request = float("-inf")

    def poll(self):
        """Read everything waiting and keep the connection alive. Never blocks for long."""
        now = time.monotonic()
        while (message := self.link.recv_match(blocking=False)) is not None:
            self._take(message, now)
        if now - self._last_hello >= 1.0:
            self._last_hello = now
            self.link.mav.heartbeat_send(mavlink.MAV_TYPE_ONBOARD_CONTROLLER,
                                         mavlink.MAV_AUTOPILOT_INVALID, 0, 0,
                                         mavlink.MAV_STATE_ACTIVE)
        # Asked again after a Pixhawk restart, because it forgets.
        if self.system and self.pose is None and now - self._last_request >= 2.0:
            self._last_request = now
            for message, per_second in ((mavlink.MAVLINK_MSG_ID_GLOBAL_POSITION_INT, 10),
                                        (mavlink.MAVLINK_MSG_ID_ATTITUDE, 20),
                                        (mavlink.MAVLINK_MSG_ID_SYS_STATUS, 1)):
                self.link.mav.command_long_send(
                    self.system, mavlink.MAV_COMP_ID_AUTOPILOT1,
                    mavlink.MAV_CMD_SET_MESSAGE_INTERVAL, 0,
                    message, 1e6 / per_second, 0, 0, 0, 0, 0)

    def _take(self, message, now):
        if message.get_srcComponent() != mavlink.MAV_COMP_ID_AUTOPILOT1:
            return
        kind = message.get_type()
        if kind == "HEARTBEAT":
            if message.autopilot != mavlink.MAV_AUTOPILOT_ARDUPILOTMEGA:
                raise RuntimeError("This Pixhawk is not running ArduPilot. See flight/README.md.")
            self.system = self.link.mav.srcSystem = message.get_srcSystem()
            self.mode = message.custom_mode
            self.armed = bool(message.base_mode & mavlink.MAV_MODE_FLAG_SAFETY_ARMED)
        elif kind == "GLOBAL_POSITION_INT":
            self._position = message
        elif kind == "ATTITUDE":
            self._attitude = message
        elif kind == "SYS_STATUS":
            self.battery_v = message.voltage_battery / 1000 if message.voltage_battery < 65535 else None
        else:
            return
        self._times[kind] = now

    def _fresh(self, kind, limit=STALE_S):
        return time.monotonic() - self._times.get(kind, float("-inf")) <= limit

    @property
    def pose(self):
        """The latest position, or None when it is old or there is no GPS position yet."""
        if not (self._fresh("GLOBAL_POSITION_INT") and self._fresh("ATTITUDE")):
            return None
        p, a = self._position, self._attitude
        if p.lat == 0 and p.lon == 0:
            return None
        return Pose(p.lat / 1e7, p.lon / 1e7, p.relative_alt / 1000, a.roll, a.pitch, a.yaw)

    @property
    def handed_over(self):
        """True while the drone is flying in Guided mode, which only the pilot's switch selects."""
        return self.armed and self.mode == GUIDED and self._fresh("HEARTBEAT", 3.0)

    @property
    def mode_name(self):
        if not self._fresh("HEARTBEAT", 3.0):
            return "no contact"
        return MODES.get(self.mode, f"mode {self.mode}")

    def fly(self, speeds):
        """ArduPilot stops by itself if these are not repeated within 3 seconds."""
        self.link.mav.set_position_target_local_ned_send(
            0, self.system, mavlink.MAV_COMP_ID_AUTOPILOT1, mavlink.MAV_FRAME_LOCAL_NED,
            SPEEDS_ONLY, 0, 0, 0, speeds.north, speeds.east, speeds.down, 0, 0, 0,
            0, speeds.turn)
