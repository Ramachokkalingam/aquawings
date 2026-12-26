"""Work out where on the water a person is, from where they appear in the picture."""

from dataclasses import dataclass
from math import cos, degrees, hypot, radians, sin, tan

EARTH_RADIUS = 6378137.0


@dataclass
class Pose:
    """Where the drone is and how it is leaning. Angles in radians, distances in metres."""

    lat: float
    lon: float
    height: float       # above the take-off point
    roll: float
    pitch: float        # nose up is positive
    yaw: float          # 0 is north, clockwise


@dataclass
class Camera:
    """A camera fixed to the front of the drone, looking forward and down."""

    view_deg: float = 66.0       # side to side, Raspberry Pi Camera Module 3 standard
    tilt_deg: float = 40.0       # below the horizon
    zoom: float = 1.0
    aspect: float = 9 / 16       # picture height divided by width


def person_offset(camera, pose, x, y, water_height=0.0):
    """Metres north and east from the drone to a point in the picture.

    x and y run from 0 to 1, starting at the top left. Returns None when the point is
    less than 10 degrees below the horizon, where a small lean moves the answer by many metres.
    """
    half = tan(radians(camera.view_deg) / 2) / camera.zoom
    right, up = (2 * x - 1) * half, (1 - 2 * y) * half * camera.aspect
    tilt = radians(camera.tilt_deg)
    forward, down = cos(tilt) + up * sin(tilt), sin(tilt) - up * cos(tilt)

    # Undo the drone's lean: roll first, then pitch, then turn to face north.
    right, down = (right * cos(pose.roll) - down * sin(pose.roll),
                   right * sin(pose.roll) + down * cos(pose.roll))
    forward, down = (forward * cos(pose.pitch) + down * sin(pose.pitch),
                     down * cos(pose.pitch) - forward * sin(pose.pitch))
    height = pose.height - water_height
    if height <= 0 or down < hypot(forward, right) * tan(radians(10)):
        return None
    forward, right = forward * height / down, right * height / down
    return (forward * cos(pose.yaw) - right * sin(pose.yaw),
            forward * sin(pose.yaw) + right * cos(pose.yaw))


def move(lat, lon, north, east):
    return (lat + degrees(north / EARTH_RADIUS),
            lon + degrees(east / (EARTH_RADIUS * cos(radians(lat)))))


def offset_between(lat, lon, to_lat, to_lon):
    """Metres north and east from the first place to the second."""
    return (radians(to_lat - lat) * EARTH_RADIUS,
            radians(to_lon - lon) * EARTH_RADIUS * cos(radians(lat)))
