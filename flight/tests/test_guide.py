from math import cos, hypot, radians, sin

import pytest

from aquaflight.geometry import Camera, Pose, move, offset_between, person_offset
from aquaflight.guide import Guide, Settings
from world import in_picture

LAT, LON = 12.97, 77.59


def pose(height=8.0, roll=0.0, pitch=0.0, yaw=0.0, north=0.0, east=0.0):
    return Pose(*move(LAT, LON, north, east), height, roll, pitch, yaw)


def test_middle_of_the_picture_is_where_the_camera_points():
    north, east = person_offset(Camera(tilt_deg=45), pose(), 0.5, 0.5)
    assert (north, east) == pytest.approx((8, 0))
    north, east = person_offset(Camera(tilt_deg=45), pose(yaw=radians(90)), 0.5, 0.5)
    assert (north, east) == pytest.approx((0, 8))


def test_right_of_the_picture_is_right_of_the_drone():
    assert person_offset(Camera(), pose(), 0.8, 0.5)[1] > 0


def test_nose_up_looks_further_and_rolling_right_looks_left():
    level = person_offset(Camera(), pose(), 0.5, 0.5)
    assert person_offset(Camera(), pose(pitch=0.1), 0.5, 0.5)[0] > level[0]
    assert person_offset(Camera(), pose(roll=0.1), 0.5, 0.5)[1] < 0


@pytest.mark.parametrize("zoom", [1, 2])
@pytest.mark.parametrize("lean", [(0, 0, 0), (0.1, -0.08, 0.6), (-0.12, 0.05, -2.5)])
def test_position_survives_a_leaning_drone(zoom, lean):
    camera, p = Camera(zoom=zoom), pose(8, *lean)
    north, east = 9.5 * cos(p.yaw), 9.5 * sin(p.yaw)
    assert person_offset(camera, p, *in_picture(camera, p, north, east)) == pytest.approx((north, east))


def test_horizon_and_ground_level_give_no_position():
    assert person_offset(Camera(tilt_deg=5), pose(), 0.5, 0.5) is None
    assert person_offset(Camera(), pose(height=0), 0.5, 0.5) is None


def fly(guide, start, person, seconds, visible=lambda t: True, allowed=lambda t: True):
    """Move a simple drone at the speeds asked for. Yields (time, pose, speeds)."""
    p, t, dt = start, 0.0, 0.1
    while t < seconds:
        north, east = offset_between(p.lat, p.lon, *person)
        spot = in_picture(guide.camera, p, north, east)
        guide.see(t, p, {1: spot} if spot and visible(t) else {})
        if t == 0:
            assert guide.confirm(t, 1)
        speeds = guide.step(t, p, allowed(t))
        yield t, p, speeds
        if speeds:
            p = Pose(*move(p.lat, p.lon, speeds.north * dt, speeds.east * dt),
                     p.height - speeds.down * dt, 0, 0, p.yaw + speeds.turn * dt)
        t += dt


def test_flies_beside_the_person_and_keeps_them_in_view():
    guide, dummy = Guide(Camera()), move(LAT, LON, 11, 5)
    for t, p, speeds in fly(guide, pose(8), dummy, 60):
        north, east = offset_between(p.lat, p.lon, *dummy)
        assert in_picture(guide.camera, p, north, east), f"out of view at {t:.1f} s"
        assert hypot(north, east) > 2.5 and p.height > 3.5
        assert hypot(speeds.north, speeds.east) <= 1.0 + 1e-9 and abs(speeds.down) <= 0.5
    assert hypot(north, east) == pytest.approx(3, abs=0.4)
    assert p.height == pytest.approx(4, abs=0.4)
    assert guide.doing == "in place, the pilot can drop"


def test_stops_when_the_person_is_lost_then_asks_again():
    guide, dummy = Guide(Camera()), move(LAT, LON, 11, 0)
    for t, p, speeds in fly(guide, pose(8), dummy, 16, visible=lambda t: t < 3):
        if 4.2 < t < 12.5:
            assert (speeds.north, speeds.east, speeds.down, speeds.turn) == (0, 0, 0, 0)
        if t > 13.2:
            assert speeds is None
    assert guide.target is None


def test_sends_nothing_until_the_pilot_hands_over():
    guide, dummy = Guide(Camera()), move(LAT, LON, 11, 0)
    for t, p, speeds in fly(guide, pose(8), dummy, 4, allowed=lambda t: t >= 2):
        assert (speeds is None) == (t < 2)


def test_follows_a_new_number_nearby_but_not_someone_else():
    guide, camera = Guide(Camera()), Camera()
    near, far = in_picture(camera, pose(), 10, 0), in_picture(camera, pose(), 10, 5)
    guide.see(0, pose(), {1: near})
    guide.confirm(0, 1)
    guide.see(0.1, pose(), {7: near, 8: far})
    assert guide.target.person == 7 and guide.target.seen == 0.1
    guide.see(0.2, pose(), {8: far})
    assert guide.target.person == 7 and guide.target.seen == 0.1
    guide.see(0.3, pose(), {7: far})           # number 7 jumped 5 m: a mix-up
    assert guide.target.seen == 0.1
    guide.cancel(7)
    assert guide.target is None


def test_cannot_confirm_someone_out_of_view():
    guide = Guide(Camera(), Settings())
    guide.see(0, pose(), {})
    assert not guide.confirm(0, 1)
