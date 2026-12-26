"""Live camera input, and a screen where the operator sees and answers alarms."""

import json
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2

PAGE = Path(__file__).with_name("screen.html")


class PiCamera:
    """The Raspberry Pi camera, with the same read() as cv2.VideoCapture.

    zoom 2 reads the middle half of the sensor, so people far away cover twice as many
    pixels and the view is half as wide.
    """

    # The Camera Module 3 mode that covers its full view. Smaller modes cut the edges off.
    SENSOR = {"output_size": (2304, 1296), "bit_depth": 10}

    def __init__(self, size=(1280, 720), zoom=1.0):
        from picamera2 import Picamera2        # only installed on the Raspberry Pi

        self.camera = Picamera2()
        # Picamera2 calls OpenCV's blue-green-red order "RGB888".
        self.camera.configure(self.camera.create_video_configuration(
            main={"size": size, "format": "RGB888"}, sensor=self.SENSOR))
        controls = {}
        if "AfMode" in self.camera.camera_controls:
            controls.update(AfMode=0, LensPosition=0.0)     # fixed on far away, no hunting
        if zoom != 1:
            left, top, width, height = self.camera.camera_properties["ScalerCropMaximum"]
            w, h = int(width / zoom), int(height / zoom)
            controls["ScalerCrop"] = (left + (width - w) // 2, top + (height - h) // 2, w, h)
        self.camera.set_controls(controls)
        self.camera.start()

    def read(self):
        return True, self.camera.capture_array()


class NewestFrame:
    """Always hand over the newest picture and skip any the detector was too slow for.

    Without this, a slow computer works through a growing queue of old pictures and the
    alarm comes later and later.
    """

    def __init__(self, capture, timeout_s=5.0):
        self.capture, self.timeout_s = capture, timeout_s
        self._ready = threading.Condition()
        self._frame, self._ended = None, False
        threading.Thread(target=self._pump, daemon=True).start()

    def _pump(self):
        try:
            while True:
                ok, frame = self.capture.read()
                if not ok:
                    break
                with self._ready:
                    self._frame = frame
                    self._ready.notify()
        finally:
            with self._ready:
                self._ended = True
                self._ready.notify()

    def read(self):
        with self._ready:
            self._ready.wait_for(lambda: self._frame is not None or self._ended, self.timeout_s)
            frame, self._frame = self._frame, None
        return frame is not None, frame


class Screen:
    """A small web page with the live picture and buttons to answer each alarm.

    The address holds a random code, so others on the same Wi-Fi cannot answer alarms.
    """

    def __init__(self, port=8000, host="0.0.0.0"):
        self.code = secrets.token_urlsafe(9)
        self._new = threading.Condition()
        self._jpeg, self._count, self._updated = b"", 0, None
        self._people, self._answers = [], []
        screen = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == f"/{screen.code}/":
                    self._send("text/html; charset=utf-8", PAGE.read_bytes())
                elif self.path == f"/{screen.code}/state":
                    self._send("application/json", json.dumps(screen.state()).encode())
                elif self.path == f"/{screen.code}/video":
                    self._video()
                else:
                    self.send_error(404)

            def do_POST(self):
                parts = self.path.strip("/").split("/")
                if (len(parts) == 3 and parts[0] == screen.code
                        and parts[1] in ("safe", "help") and parts[2].isdigit()):
                    screen.answer(int(parts[2]), parts[1])
                    self._send("application/json", b"{}")
                else:
                    self.send_error(404)

            def _send(self, kind, body):
                self.send_response(200)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def _video(self):
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                last = 0
                try:
                    while True:
                        with screen._new:
                            screen._new.wait_for(lambda: screen._count != last, 5)
                            if screen._count == last:
                                continue
                            last, jpeg = screen._count, screen._jpeg
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                         + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
                except OSError:
                    pass                          # the browser closed the page

            def log_message(self, *_):
                pass

        self.server = ThreadingHTTPServer((host, port), Handler)
        self.server.daemon_threads = True
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def show(self, frame, statuses):
        width = min(960, frame.shape[1])
        small = cv2.resize(frame, (width, round(frame.shape[0] * width / frame.shape[1])))
        jpeg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 70])[1].tobytes()
        with self._new:
            self._jpeg, self._count, self._updated = jpeg, self._count + 1, time.monotonic()
            self._people = [{"person": s.track_id, "state": s.state, "reason": s.reason,
                             "seconds": round(s.seconds)} for s in statuses]
            self._new.notify_all()

    def state(self):
        with self._new:
            age = None if self._updated is None else round(time.monotonic() - self._updated, 1)
            return {"picture_age_s": age, "people": self._people}

    def answer(self, person, answer):
        with self._new:
            self._answers.append((person, answer))

    def take_answers(self):
        with self._new:
            answers, self._answers = self._answers, []
        return answers

    def close(self):
        self.server.shutdown()
        self.server.server_close()
