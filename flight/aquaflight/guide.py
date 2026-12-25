"""Fly slowly to a spot beside a person the operator has marked as needing help.

This only works out speeds. It has no way to arm, take off, change mode, land or drop
the lifebuoy: the pilot does all of those from the transmitter.
"""

from dataclasses import dataclass
from math import atan2, cos, hypot, pi, sin

from .geometry import move, offset_between, person_offset


@dataclass
class Settings:
    stand_off_m: float = 3.0         # stop this far to the side of the person
    drop_height_m: float = 4.0       # above the water
    max_speed: float = 1.0           # metres per second
    max_climb: float = 0.5
    max_turn: float = 0.5            # radians per second
    lost_after_s: float = 1.0        # not seen for this long: stop and hover
    forget_after_s: float = 10.0     # not seen for this long: the operator must confirm again
    same_person_m: float = 3.0       # a new number this close is still the same person
    water_height_m: float = 0.0      # water level compared with the take-off point


@dataclass
class Speeds:
    north: float = 0.0
    east: float = 0.0
    down: float = 0.0
    turn: float = 0.0


@dataclass
class _Target:
    person: int
    lat: float
    lon: float
    seen: float


def _limit(value, low, high):
    return max(low, min(high, value))


class Guide:
    def __init__(self, camera, settings=None):
        self.camera = camera
        self.settings = settings or Settings()
        self.target = None
        self.places = {}             # person number -> (lat, lon) in the latest picture
        self.doing = "watching"

    def locate(self, pose, x, y):
        """Latitude and longitude of a point in the picture, or None."""
        offset = person_offset(self.camera, pose, x, y, self.settings.water_height_m)
        return move(pose.lat, pose.lon, *offset) if offset else None

    def see(self, now, pose, people):
        """Feed one picture: people is {number: (x, y)} for everyone visible right now."""
        self.places = {}
        for person, (x, y) in people.items():
            place = self.locate(pose, x, y)
            if place:
                self.places[person] = place
        t = self.target
        if t is None:
            return
        if t.person not in people:       # the tracker may have given them a new number
            near = [(self._apart(t, place), person) for person, place in self.places.items()]
            if near and min(near)[0] <= self.settings.same_person_m:
                t.person = min(near)[1]
        place = self.places.get(t.person)
        # A sudden jump is more likely a mix-up than a person, so it does not count as seen.
        if place and self._apart(t, place) <= self.settings.same_person_m:
            t.lat += 0.3 * (place[0] - t.lat)
            t.lon += 0.3 * (place[1] - t.lon)
            t.seen = now

    def confirm(self, now, person):
        """The operator pressed "Needs help". Returns False if their place is not known."""
        place = self.places.get(person)
        if place is None:
            return False
        self.target = _Target(person, *place, now)
        return True

    def cancel(self, person):
        """The operator pressed "Person is safe"."""
        if self.target and self.target.person == person:
            self.target = None

    @staticmethod
    def _apart(target, place):
        return hypot(*offset_between(target.lat, target.lon, *place))

    def step(self, now, pose, allowed):
        """Speeds to fly right now, or None to send nothing.

        allowed is True only while the pilot has handed over control.
        """
        s, t = self.settings, self.target
        if t and now - t.seen > s.forget_after_s:
            t = self.target = None
        if t is None:
            self.doing = "watching"
            return None
        if not allowed:
            self.doing = "ready, waiting for the pilot's switch"
            return None
        if now - t.seen > s.lost_after_s:
            self.doing = "lost sight of the person, hovering"
            return Speeds()

        north, east = offset_between(pose.lat, pose.lon, t.lat, t.lon)
        distance, height = hypot(north, east), pose.height - s.water_height_m
        gap = distance - s.stand_off_m
        bearing = atan2(east, north)
        swing = (bearing - pose.yaw + pi) % (2 * pi) - pi
        if distance < 0.5:               # the direction means nothing right above them
            swing = 0.0

        # Come down along a slope of about 50 degrees, so the person stays in the picture.
        wanted = max(s.drop_height_m, min(height, 1.2 * distance))
        down = _limit(0.5 * (height - wanted), -s.max_climb, s.max_climb)
        speed = 0.0 if abs(gap) < 0.3 else _limit(0.4 * gap, -0.5, s.max_speed)
        if speed > 0 and (abs(swing) > 0.5 or height > 1.45 * distance):
            speed = 0.0                  # turn or descend first
        arrived = speed == 0.0 and abs(gap) < 0.3 and abs(height - s.drop_height_m) < 0.4
        self.doing = "in place, the pilot can drop" if arrived else "flying to the person"
        return Speeds(speed * cos(bearing), speed * sin(bearing), down,
                      _limit(swing, -s.max_turn, s.max_turn))
