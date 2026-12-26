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
    dropout_s: float = 1.0           # the detector may lose a person this long, as in splashing
    drowning_vote: float = 0.6       # share of frames the detector itself said "drowning"


@dataclass
class Observation:
    """One detected person in one frame, in stabilised picture coordinates."""

    track_id: int
    box: tuple                # x1, y1, x2, y2 in pixels
    in_water: bool = True
    looks_drowning: bool = False
    sure: bool = True         # False: a weak detection, enough to follow but not to alarm


@dataclass
class Status:
    track_id: int             # the person's own number, kept when the tracker renumbers them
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
    visible_s: float = 0.0       # time clearly seen, without the gaps
    timer: float = 0.0
    reason: str = ""
    near_edge: bool = False
    alarmed: bool = False
    safe: bool = False


class DistressMonitor:
    def __init__(self, settings=None):
        self.settings = settings or Settings()
        self.people = {}           # person's number -> _Person
        self._person_of = {}       # tracker's number -> person's number
        self._count = 0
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
        in_water = []
        for obs in observations:
            if obs.in_water:
                in_water.append(obs)
            else:
                self.people.pop(self._person_of.pop(obs.track_id, None), None)

        # People the tracker still knows come first, so a new number cannot take their place.
        seen, new = {}, []
        for obs in in_water:
            person = self._person_of.get(obs.track_id)
            if person in self.people and person not in seen:
                seen[person] = obs
            else:
                new.append(obs)
        for obs in new:
            person = self._recognise(obs, seen)
            if person is None:
                self._count += 1
                person = self._count
            self._person_of[obs.track_id] = person
            seen[person] = obs
        for person, obs in seen.items():
            self._observe(now, dt, person, obs, frame_size)

        for person in list(self.people):
            if person not in seen and not self._missing(now, self.people[person], frame_size):
                del self.people[person]
        self._person_of = {t: n for t, n in self._person_of.items() if n in self.people}
        return [self._status(person, p) for person, p in self.people.items()]

    def _recognise(self, obs, seen):
        """Trackers give a person a new number after losing them. Find who it was, or None."""
        x1, y1, x2, y2 = obs.box
        nearest, best = None, self.settings.same_person_distance * max(x2 - x1, y2 - y1)
        for person, p in self.people.items():
            if person in seen:
                continue
            a1, b1, a2, b2 = p.box
            distance = float(np.hypot((x1 + x2 - a1 - a2) / 2, (y1 + y2 - b1 - b2) / 2))
            if distance < best:
                nearest, best = person, distance
        return nearest

    def _observe(self, now, dt, person, obs, frame_size):
        s = self.settings
        p = self.people.get(person)
        if p is None:
            p = self.people[person] = _Person(first_seen=now)
        elif obs.sure:
            p.visible_s += dt
        if p.reason == "vanished" and not s.flood:      # they came back up
            p.timer, p.reason, p.alarmed = 0.0, "", False
        x1, y1, x2, y2 = obs.box
        p.history.append((now, (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1,
                          obs.looks_drowning))
        while p.history and now - p.history[0][0] > s.window_s:
            p.history.popleft()
        p.box, p.last_seen = tuple(obs.box), now
        p.near_edge = self._near_edge(obs.box, frame_size)

        if s.flood and p.safe:
            p.reason, p.timer, p.alarmed = "", 0.0, False
            return
        if s.flood:
            p.reason, p.timer = "in flood water", p.visible_s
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
        gone = now - p.last_seen
        if gone < s.dropout_s:
            return True
        if p.near_edge or p.visible_s < (s.flood_alarm_s if s.flood else s.min_history_s):
            return False
        if self._near_edge(p.box, frame_size):      # the camera panned away
            return False
        p.reason, p.timer = "vanished", gone
        p.alarmed = p.alarmed or gone >= s.vanished_alarm_s
        return True

    def _near_edge(self, box, frame_size):
        width, height = frame_size
        mx, my = width * self.settings.edge_margin, height * self.settings.edge_margin
        x1, y1, x2, y2 = box
        return x1 < mx or y1 < my or x2 > width - mx or y2 > height - my

    @staticmethod
    def _status(person, p):
        state = "alarm" if p.alarmed else ("watch" if p.reason else "ok")
        return Status(person, state, p.reason, round(p.timer, 2), p.box)

    def clear(self, person):
        """An operator says this person is safe.

        Normally their record starts again, so they can raise a new alarm later. In a flood
        that would be 2 seconds later, so they stay quiet unless they vanish.
        """
        if self.settings.flood and person in self.people:
            self.people[person].safe = True
            self.people[person].alarmed = False
        else:
            self.people.pop(person, None)
