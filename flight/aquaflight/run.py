"""Run the detection AI on the drone and connect it to the Pixhawk.

    python -m aquaflight.run --weights aquawings26s_ncnn_model --zoom 2      # watch only
    python -m aquaflight.run --weights aquawings26s_ncnn_model --guide       # may fly to a dummy

Without --guide the Raspberry Pi never steers. With it, the drone moves only while the
pilot's switch is on Guided and the operator has pressed "Needs help" for a person.
"""

import argparse

import cv2

from aquawatch.distress import DistressMonitor, Settings as AlarmSettings
from aquawatch.live import NewestFrame, PiCamera
from aquawatch.run import watch

from .flight import Flight, FlightScreen
from .geometry import Camera
from .guide import Guide, Settings
from .pixhawk import Pixhawk


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", required=True, help="trained model file or folder")
    parser.add_argument("--source", default="picamera", help="picamera or a camera number")
    parser.add_argument("--pixhawk", default="/dev/ttyAMA0", help="serial port, or tcp:host:port for a simulator")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--guide", action="store_true",
                        help="let the drone fly itself to the marked person. Use a dummy, never a real person")
    parser.add_argument("--screen", type=int, default=8000, metavar="PORT")
    parser.add_argument("--zoom", type=float, default=1.0)
    parser.add_argument("--tilt", type=float, default=40.0, help="camera angle below the horizon, degrees")
    parser.add_argument("--view", type=float, default=66.0, help="camera view side to side, degrees")
    parser.add_argument("--water-height", type=float, default=0.0,
                        help="water level compared with the take-off point, metres (below is negative)")
    parser.add_argument("--stand-off", type=float, default=3.0, help="metres to stay from the person")
    parser.add_argument("--drop-height", type=float, default=4.0, help="metres above the water")
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--log", default="flight.jsonl")
    args = parser.parse_args()
    if args.stand_off < 2 or args.drop_height < 3:
        parser.error("--stand-off must be at least 2 and --drop-height at least 3")
    if args.guide and args.zoom != 1:
        parser.error("--guide needs --zoom 1: zoomed in, the dummy leaves the picture on the way down")

    from aquawatch.detector import PersonTracker

    if args.source == "picamera":
        capture = PiCamera(zoom=args.zoom)
    else:
        if args.zoom != 1:
            parser.error("--zoom works with picamera only")
        capture = cv2.VideoCapture(int(args.source))
        if not capture.isOpened():
            raise SystemExit(f"Could not open camera {args.source}")

    guide = Guide(Camera(args.view, args.tilt, args.zoom),
                  Settings(stand_off_m=args.stand_off, drop_height_m=args.drop_height,
                           water_height_m=args.water_height))
    with open(args.log, "a") as log:
        flight = Flight(Pixhawk(args.pixhawk, args.baud), guide, steer=args.guide, log=log).start()
        screen = FlightScreen(args.screen, flight)
        print(f"Alarm screen: http://<this computer's address>:{screen.port}/{screen.code}/", flush=True)
        print("Steering is ON when the pilot selects Guided." if args.guide else "Watching only.", flush=True)
        try:
            watch(NewestFrame(capture), PersonTracker(args.weights, args.confidence, args.image_size),
                  flight.alarm, live=True, screen=screen, on_answer=flight.answer,
                  monitor=DistressMonitor(AlarmSettings()))
        except KeyboardInterrupt:
            pass
        finally:
            flight.close()
            screen.close()


if __name__ == "__main__":
    main()
