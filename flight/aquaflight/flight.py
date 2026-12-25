"""Join the detection AI, the alarm screen and the Pixhawk together."""

import json
import threading
import time

from aquawatch.live import Screen

from .guide import Speeds


class Flight:
    """Runs beside the detector, 10 times a second, so a slow picture never delays the flying."""

    def __init__(self, pixhawk, guide, steer=False, log=None):
        self.pixhawk, self.guide, self.steer, self.log = pixhawk, guide, steer, log
        self.note = ""
        self.error = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._sending = False
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._thread.start()
        return self

    def close(self):
        self._stop.set()
        self._thread.join(2)

    def _run(self):
        try:
            while not self._stop.wait(0.1):
                self.tick()
        except Exception as problem:         # shown on the screen; the drone hovers
            self.error = f"Flight link stopped: {problem}"
            print(self.error, flush=True)
        finally:
            if self._sending and self.pixhawk.handed_over:
                self.pixhawk.fly(Speeds())

    def tick(self):
        with self._lock:
            self.pixhawk.poll()
            pose = self.pixhawk.pose
            handed_over = self.pixhawk.handed_over
            speeds = None
            if pose is not None:
                speeds = self.guide.step(time.monotonic(), pose, self.steer and handed_over)
            if speeds is None and self._sending and handed_over:
                speeds = Speeds()            # one last "stop" when the target is cancelled
                self._sending = False
            elif speeds is not None:
                self._sending = True
            if speeds is not None:
                self.pixhawk.fly(speeds)
            if not handed_over:
                self._sending = False

    # Called by the detector and the alarm screen.

    def see(self, statuses, width, height):
        people = {s.track_id: ((s.box[0] + s.box[2]) / 2 / width, (s.box[1] + s.box[3]) / 2 / height)
                  for s in statuses if s.reason != "vanished"}
        with self._lock:
            self.guide.camera.aspect = height / width
            pose = self.pixhawk.pose
            if pose is not None:
                self.guide.see(time.monotonic(), pose, people)

    def alarm(self, event):
        """Add the person's position, so rescuers can be sent to it."""
        with self._lock:
            pose = self.pixhawk.pose
            place = self.guide.locate(pose, event["x"], event["y"]) if pose else None
        if place:
            event = {**event, "lat": round(place[0], 7), "lon": round(place[1], 7),
                     "map": map_link(*place)}
        self._write("ALARM", event)

    def answer(self, event):
        with self._lock:
            if event["answer"] == "safe":
                self.guide.cancel(event["person"])
                self.note = ""
            elif self.guide.confirm(time.monotonic(), event["person"]):
                self.note = ""
            else:
                self.note = f"Could not work out where person {event['person']} is. Fly by hand."
        self._write("OPERATOR", event)

    def _write(self, kind, event):
        line = json.dumps({"kind": kind, "unix_time": round(time.time(), 1), **event})
        print(line, flush=True)
        if self.log:
            self.log.write(line + "\n")
            self.log.flush()

    def state(self):
        with self._lock:
            pose, target = self.pixhawk.pose, self.guide.target
            if self.error or self.note:
                doing = self.error or self.note
            elif pose is None:
                doing = "No position from the Pixhawk"
            elif not self.steer:
                doing = "watching only"
            else:
                doing = self.guide.doing
            return {"mode": self.pixhawk.mode_name, "armed": self.pixhawk.armed, "doing": doing,
                    "height_m": round(pose.height, 1) if pose else None,
                    "battery_v": self.pixhawk.battery_v,
                    "person_map": map_link(target.lat, target.lon) if target else None}


def map_link(lat, lon):
    return f"https://maps.google.com/?q={lat:.7f},{lon:.7f}"


class FlightScreen(Screen):
    """The alarm screen, with a line about the drone. It also passes each picture's people on."""

    def __init__(self, port, flight, **kwargs):
        self.flight = flight
        super().__init__(port, **kwargs)

    def show(self, frame, statuses):
        self.flight.see(statuses, frame.shape[1], frame.shape[0])
        super().show(frame, statuses)

    def state(self):
        return {**super().state(), "drone": self.flight.state()}
