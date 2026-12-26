"""A pretend camera: where a point on the water would appear in the picture."""

from math import cos, radians, sin, tan


def in_picture(camera, pose, north, east):
    """(x, y) from 0 to 1 for a point given in metres from the drone, or None if out of view."""
    forward = north * cos(pose.yaw) + east * sin(pose.yaw)
    right = -north * sin(pose.yaw) + east * cos(pose.yaw)
    down = pose.height
    forward, down = (forward * cos(pose.pitch) - down * sin(pose.pitch),
                     forward * sin(pose.pitch) + down * cos(pose.pitch))
    right, down = (right * cos(pose.roll) + down * sin(pose.roll),
                   down * cos(pose.roll) - right * sin(pose.roll))
    tilt = radians(camera.tilt_deg)
    ahead = forward * cos(tilt) + down * sin(tilt)
    below = down * cos(tilt) - forward * sin(tilt)
    if ahead <= 0:
        return None
    half = tan(radians(camera.view_deg) / 2) / camera.zoom
    x = 0.5 + right / ahead / half / 2
    y = 0.5 + below / ahead / half / camera.aspect / 2
    return (x, y) if 0 <= x <= 1 and 0 <= y <= 1 else None
