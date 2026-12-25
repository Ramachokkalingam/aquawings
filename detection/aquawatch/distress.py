"""Decide whether a tracked person in the water needs help.

One photo rarely shows drowning, so this looks at how each person moves over
several seconds. It raises an alarm for three patterns:

  struggling  stays in one place while the body bobs or thrashes
  motionless  stays in one place and barely moves at all
  vanished    was in open water, then disappeared from view

In a flood the current carries people along, so "still moving" does not mean safe. With
flood=True everyone seen for 2 seconds raises an alarm, reason "in flood water".

Distances are measured in body sizes, so the rules do not depend on how high the
drone is flying. The default thresholds are starting guesses. Tune them on your
own pool footage before quoting any accuracy number.
"""

from collections import deque
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Settings:
    window_s: float = 6.0            # how much recent movement to look at
    min_history_s: float = 4.0       # say nothing about a person before this
    still_speed: float = 0.15        # body sizes per second; slower is "staying in place"
    struggle_motion: float = 0.06    # bobbing or thrashing, as a fraction of body size
    struggling_alarm_s: float = 8.0
    motionless_alarm_s: float = 12.0
    vanished_alarm_s: float = 5.0
    flood: bool = False
    flood_alarm_s: float = 2.0
    recover_rate: float = 2.0        # how fast the timer runs down once they look fine
    edge_margin: float = 0.05        # leaving through the picture edge is not vanishing
    same_person_distance: float = 1.5  # body sizes; a new track this close is the same person
    drowning_vote: float = 0.6       # share of frames the detector itself said "drowning"


@dataclass
class Observation:
    """One detected person in one frame, in stabilised picture coordinates."""

    track_id: int
    box: tuple                # x1, y1, x2, y2 in pixels
    in_water: bool = True
    looks_drowning: bool = False


@dataclass
class Status:
    track_id: int
    state: str                # "ok", "watch" or "alarm"
    reason: str               # "", "struggling", "motionless", "vanished" or "in flood water"
    seconds: float            # how long the current pattern has lasted
    box: tuple


@dataclass
class _Person:
    history: deque = field(default_factory=deque)   # (time, cx, cy, w, h, looks_drowning)
    box: tuple = (0, 0, 0, 0)
    first_seen: float = 0.0
    last_seen: float = 0.0
    timer: float = 0.0
    reason: str = ""
    near_edge: bool = False
    alarmed: bool = False


class DistressMonitor:
    def __init__(self, settings=None):
        self.settings = settings or Settings()
        self.people = {}
        self._last_time = None

    def move_camera(self, matrix):
        """Shift remembered positions by a 2x3 matrix when the drone itself moves."""
        a, t = np.asarray(matrix)[:, :2], np.asarray(matrix)[:, 2]
        scale = float(np.sqrt(abs(np.linalg.det(a))))
        for p in self.people.values():
            moved = deque()
            for when, cx, cy, w, h, vote in p.history:
                x, y = a @ (cx, cy) + t
                moved.append((when, x, y, w * scale, h * scale, vote))
            p.history = moved
            x1, y1, x2, y2 = p.box
            cx, cy = a @ ((x1 + x2) / 2, (y1 + y2) / 2) + t
            w, h = (x2 - x1) * scale, (y2 - y1) * scale
            p.box = (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)

    def update(self, now, observations, frame_size):
        """Feed one frame. Returns a Status for every person being followed."""
        dt = 0.0 if self._last_time is None else max(0.0, now - self._last_time)
        self._last_time = now
        visible = {obs.track_id for obs in observations}
        seen = set()
        for obs in observations:
            if not obs.in_water:
                self.people.pop(obs.track_id, None)
                continue
            seen.add(obs.track_id)
            if obs.track_id not in self.people:
                self._take_over(obs, visible)
            self._observe(now, dt, obs, frame_size)

        statuses = []
        for track_id in list(self.people):
            p = self.people[track_id]
            if track_id not in seen and not self._missing(now, p, frame_size):
                del self.people[track_id]
                continue
            statuses.append(self._status(track_id, p))
        return statuses

    def _take_over(self, obs, visible):
        """Trackers give a person a new number after losing them. Keep their record."""
        x1, y1, x2, y2 = obs.box
        body = max(x2 - x1, y2 - y1)
        nearest, best = None, self.settings.same_person_distance * body
        for track_id, p in self.people.items():
            if track_id in visible:
                continue
            a1, b1, a2, b2 = p.box
            distance = float(np.hypot((x1 + x2 - a1 - a2) / 2, (y1 + y2 - b1 - b2) / 2))
            if distance < best:
                nearest, best = track_id, distance
        if nearest is not None:
            self.people[obs.track_id] = self.people.pop(nearest)

    def _observe(self, now, dt, obs, frame_size):
        s = self.settings
        p = self.people.get(obs.track_id)
        if p is None:
            p = self.people[obs.track_id] = _Person(first_seen=now)
        if p.reason == "vanished":           # they came back up
            p.timer, p.reason, p.alarmed = 0.0, "", False
        x1, y1, x2, y2 = obs.box
        p.history.append((now, (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1,
                          obs.looks_drowning))
        while p.history and now - p.history[0][0] > s.window_s:
            p.history.popleft()
        p.box, p.last_seen = tuple(obs.box), now
        p.near_edge = self._near_edge(obs.box, frame_size)

        if s.flood:
            p.reason, p.timer = "in flood water", now - p.first_seen
            p.alarmed = p.alarmed or p.timer >= s.flood_alarm_s
            return
        pattern = self._pattern(now, p)
        if pattern:
            p.timer += dt
            p.reason = pattern
            limit = s.struggling_alarm_s if pattern == "struggling" else s.motionless_alarm_s
            p.alarmed = p.alarmed or p.timer >= limit
        else:
            p.timer = max(0.0, p.timer - dt * s.recover_rate)
            if p.timer == 0.0:
                p.reason, p.alarmed = "", False

    def _pattern(self, now, p):
        s = self.settings
        if now - p.first_seen < s.min_history_s or len(p.history) < 5:
            return ""
        rows = np.array([row[:5] for row in p.history], dtype=float)
        t, centre, size = rows[:, 0], rows[:, 1:3], rows[:, 3:5]
        body = float(np.median(size.max(axis=1)))
        span = t[-1] - t[0]
        if body <= 0 or span <= 0:
            return ""
        # Fit a straight line: its slope is travel, what is left over is bobbing.
        design = np.column_stack([t - t.mean(), np.ones(len(t))])
        fit, *_ = np.linalg.lstsq(design, centre, rcond=None)
        speed = float(np.linalg.norm(fit[0])) / body
        wobble = float(np.sqrt(((centre - design @ fit) ** 2).sum(axis=1).mean())) / body
        reshaping = float(size.std(axis=0).max()) / body
        if speed >= s.still_speed:
            return ""
        votes = np.mean([row[5] for row in p.history])
        if max(wobble, reshaping) >= s.struggle_motion or votes >= s.drowning_vote:
            return "struggling"
        return "motionless"

    def _missing(self, now, p, frame_size):
        """Handle a person not seen this frame. Returns False to forget them."""
        s = self.settings
        seen_enough = s.flood_alarm_s if s.flood else s.min_history_s
        if p.near_edge or p.last_seen - p.first_seen < seen_enough:
            return False
        if self._near_edge(p.box, frame_size):      # the camera panned away
            return False
        gone = now - p.last_seen
        if gone >= 1.0:                              # ignore short detector drop-outs
            p.reason, p.timer = "vanished", gone
            p.alarmed = p.alarmed or gone >= s.vanished_alarm_s
        return True

    def _near_edge(self, box, frame_size):
        width, height = frame_size
        mx, my = width * self.settings.edge_margin, height * self.settings.edge_margin
        x1, y1, x2, y2 = box
        return x1 < mx or y1 < my or x2 > width - mx or y2 > height - my

    @staticmethod
    def _status(track_id, p):
        state = "alarm" if p.alarmed else ("watch" if p.reason else "ok")
        return Status(track_id, state, p.reason, round(p.timer, 2), p.box)

    def clear(self, track_id):
        """Forget a person, for example once an operator says they are safe."""
        self.people.pop(track_id, None)
