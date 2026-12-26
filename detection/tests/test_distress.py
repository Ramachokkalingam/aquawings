import math
import random

import numpy as np
import pytest

from aquawatch.distress import DistressMonitor, Observation, Settings

SIZE = (1280, 720)
FPS = 10


def play(seconds, path, monitor=None, start=0.0, **extra):
    """path(t) gives (cx, cy, w, h), or None when the person cannot be seen."""
    monitor = monitor or DistressMonitor()
    noise = random.Random(1)
    first_alarm, statuses = None, []
    for i in range(int(seconds * FPS)):
        t = start + i / FPS
        spot, seen = path(t), []
        if spot:
            cx, cy, w, h = (v + noise.gauss(0, 0.6) for v in spot)
            seen = [Observation(1, (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2), **extra)]
        statuses = monitor.update(t, seen, SIZE)
        alarm = next((s for s in statuses if s.state == "alarm"), None)
        if alarm and first_alarm is None:
            first_alarm = (t, alarm.reason)
    return first_alarm, statuses


def struggling(t):
    return 640, 360 + 8 * math.sin(5 * t), 60, 60 + 10 * math.sin(7 * t)


def test_swimmer_crossing_is_fine():
    alarm, _ = play(30, lambda t: (150 + 30 * t, 360 + 5 * math.sin(6 * t), 70, 40))
    assert alarm is None


def test_struggling_person_raises_alarm():
    alarm, _ = play(30, struggling)
    assert alarm[1] == "struggling" and 8 <= alarm[0] <= 14


def test_motionless_person_raises_alarm():
    alarm, _ = play(30, lambda t: (640, 360, 60, 60))
    assert alarm[1] == "motionless" and 12 <= alarm[0] <= 18


def test_vanishing_in_open_water_raises_alarm():
    alarm, _ = play(30, lambda t: (300 + 30 * t, 360, 60, 40) if t < 8 else None)
    assert alarm[1] == "vanished" and 12.5 <= alarm[0] <= 14


def test_short_dropout_is_ignored():
    alarm, _ = play(16, lambda t: None if 8 < t < 10 else (300 + 30 * t, 360, 60, 40))
    assert alarm is None


def test_leaving_the_picture_is_not_vanishing():
    alarm, statuses = play(30, lambda t: (900 + 40 * t, 360, 60, 40) if t < 8.8 else None)
    assert alarm is None and statuses == []


def test_resting_then_swimming_on_is_fine():
    alarm, statuses = play(30, lambda t: (400 + 40 * max(0, t - 9), 360, 60, 50))
    assert alarm is None and statuses[0].state == "ok"


def test_person_out_of_water_is_ignored():
    alarm, statuses = play(30, struggling, in_water=False)
    assert alarm is None and statuses == []


def test_detector_drowning_label_speeds_up_a_still_person():
    alarm, _ = play(30, lambda t: (640, 360, 60, 60), looks_drowning=True)
    assert alarm[1] == "struggling"


def test_alarm_clears_when_person_swims_off():
    monitor = DistressMonitor()
    alarm, _ = play(16, struggling, monitor)
    assert alarm
    _, statuses = play(24, lambda t: (640 - 25 * (t - 16), 360, 60, 50), monitor, start=16)
    assert statuses[0].state == "ok"


@pytest.mark.parametrize("size", [20, 200])
def test_result_does_not_depend_on_height(size):
    k = size / 60
    alarm, _ = play(30, lambda t: (640, 360 + k * 8 * math.sin(5 * t), size, size))
    assert alarm[1] == "struggling"


def test_drone_drift_does_not_look_like_swimming():
    monitor, alarm = DistressMonitor(), None
    drift = 3.0                                      # pixels per frame
    for i in range(200):
        t = i / FPS
        monitor.move_camera(np.array([[1, 0, drift if i else 0], [0, 1, 0]]))
        cx = 300 + drift * i
        bob = 8 * math.sin(5 * t)
        box = (cx - 30, 330 + bob, cx + 30, 390 + bob)
        for s in monitor.update(t, [Observation(1, box)], SIZE):
            alarm = alarm or (s.state == "alarm" and s.reason)
    assert alarm == "struggling"


def test_new_track_number_does_not_restart_the_clock():
    monitor, first = DistressMonitor(), None
    for i in range(300):
        t = i / FPS
        cx, cy, w, h = struggling(t)
        box = (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
        for s in monitor.update(t, [Observation(1 + i // 60, box)], SIZE):
            if s.state == "alarm" and first is None:
                first = t
    assert first is not None and first <= 14
    assert len(monitor.people) == 1


def test_coming_back_up_under_a_new_number_ends_the_vanished_alarm():
    monitor = DistressMonitor()
    alarm, _ = play(16, lambda t: (300 + 30 * t, 360, 60, 40) if t < 8 else None, monitor)
    assert alarm[1] == "vanished"
    statuses = monitor.update(16.0, [Observation(9, (520, 340, 580, 380))], SIZE)
    assert [(s.track_id, s.state) for s in statuses] == [(1, "ok")]


def test_flood_mode_alarms_for_someone_carried_by_the_current():
    def swept(t):
        return 100 + 60 * t, 360, 60, 40

    assert play(15, swept)[0] is None                # pool rules see a normal swimmer
    alarm, _ = play(15, swept, DistressMonitor(Settings(flood=True)))
    assert alarm[1] == "in flood water" and alarm[0] <= 2.2


def test_flood_mode_reports_someone_going_under():
    monitor = DistressMonitor(Settings(flood=True))
    _, statuses = play(12, lambda t: (300 + 30 * t, 360, 60, 40) if t < 4 else None, monitor)
    assert statuses[0].state == "alarm" and statuses[0].reason == "vanished"


def alarms_raised(monitor, frames):
    """frames: a list of {tracker number: (cx, cy)} at FPS. Returns who alarmed, in order."""
    raised, active = [], set()
    for i, people in enumerate(frames):
        seen = [Observation(n, (x - 20, y - 20, x + 20, y + 20)) for n, (x, y) in people.items()]
        now = {s.track_id for s in monitor.update(i / FPS, seen, SIZE) if s.state == "alarm"}
        raised += sorted(now - active)
        active = now
    return raised


def test_flood_mode_raises_one_alarm_per_person_when_the_tracker_renumbers():
    frames = [{1 + i // 15: (400, 300), 100 + i // 25: (460, 300)} for i in range(100)]
    assert alarms_raised(DistressMonitor(Settings(flood=True)), frames) == [1, 2]


def test_flood_mode_notices_someone_the_detector_sees_half_the_time():
    frames = [{i: (400, 300)} if i % 6 < 3 else {} for i in range(80)]
    assert alarms_raised(DistressMonitor(Settings(flood=True)), frames) == [1]


def test_flood_mode_does_not_alarm_again_when_someone_comes_back_up():
    frames = [{1: (400, 300)}] * 30 + [{}] * 60 + [{2: (400, 300)}] * 40
    assert alarms_raised(DistressMonitor(Settings(flood=True)), frames) == [1]


def test_flood_mode_stays_quiet_about_someone_marked_safe_until_they_vanish():
    monitor = DistressMonitor(Settings(flood=True))
    assert alarms_raised(monitor, [{1: (400, 300)}] * 30) == [1]
    monitor.clear(1)
    box = (380, 280, 420, 320)
    for i in range(30, 90):
        assert monitor.update(i / FPS, [Observation(1, box)], SIZE)[0].state == "ok"
    for i in range(90, 150):
        statuses = monitor.update(i / FPS, [], SIZE)
    assert (statuses[0].state, statuses[0].reason) == ("alarm", "vanished")


def test_two_people_side_by_side_keep_their_own_numbers():
    monitor = DistressMonitor()
    pair = [Observation(5, (380, 280, 420, 320)), Observation(6, (430, 280, 470, 320))]
    monitor.update(0.0, pair, SIZE)
    # The tracker loses 5 and gives that person number 7, while 6 is still followed.
    statuses = monitor.update(0.1, [Observation(7, pair[0].box), pair[1]], SIZE)
    assert {s.track_id: s.box[0] for s in statuses} == {1: 380, 2: 430}


def test_weak_detections_alone_do_not_raise_a_flood_alarm():
    monitor = DistressMonitor(Settings(flood=True))
    for i in range(100):
        sure = i % 10 == 0
        statuses = monitor.update(i / FPS, [Observation(1, (380, 280, 420, 320), sure=sure)], SIZE)
    assert statuses[0].state == "watch"
