# Flight software

This runs on the drone's Raspberry Pi 5. It joins the drowning detection AI in `../detection` to a Pixhawk 2.4.8 and shows both on the alarm screen.

- Every alarm gets the person's estimated GPS position and a Google Maps link.
- With `--guide`, the drone can fly itself to about 3 m beside a marked dummy and come down to 4 m.
- The pilot arms, takes off, drops the lifebuoy and lands. The Pi has no code for any of those.

It has flown only in ArduPilot's simulator. It has not run on a real Pi or Pixhawk.

## Who controls what

| Switch | Up | Middle | Down |
|---|---|---|---|
| Channel 5, three positions | Guided: the Pi may steer | Loiter: the pilot flies, GPS holds position | RTL: return to the take-off point |
| Channel 6, two positions | hold the lifebuoy | | drop it |

The Pi steers only while all of these are true:

1. The program was started with `--guide`.
2. The pilot has channel 5 on Guided.
3. Someone pressed "Needs help" for that person on the alarm screen.
4. The camera saw them within the last second.

Move channel 5 to the middle to take over at any moment. If the Pi stops, the drone stops and hovers about a second later. If the transmitter is lost, the drone returns to the take-off point.

Never use `--guide` with a person in the water. Fly the volunteer part of the demo without it.

## Radio

These steps are for the FlySky FS-i6 with the **FS-iA6B** receiver. The older FS-iA6, without the B, has no PPM output, so it cannot plug straight into the Pixhawk. The menu names come from FlySky's manual and user guides. Yours may differ slightly.

Hold OK to open the menu, and hold Cancel to save each page.

1. System setup, RX setup, PPM output: turn it on. Connect the receiver's PPM/CH1 pins to the Pixhawk's RC IN (signal, 5 V and ground).
2. Functions setup, Aux. channels: set channel 5 to SwC and channel 6 to SwA.
3. In Mission Planner, run the radio calibration with the end points at 100%.
4. Set the failsafe, so the Pixhawk notices when the transmitter is lost:
   1. Functions setup, End points: set the low end of channel 3 (throttle) to 120%.
   2. Throttle stick fully down, SwA up. In System setup, RX setup, Failsafe, save channels 3 and 6.
   3. Put the low end of channel 3 back to 100%.
5. Propellers off, look at the radio calibration page in Mission Planner:
   - SwC should read about 1000 up, 1500 in the middle and 2000 down.
   - SwA should read about 1000 up and 2000 down. If a switch is the wrong way round, reverse that channel on the transmitter.
   - Switch the transmitter off. Channel 3 must fall below 975, Mission Planner must show a radio failsafe, and the lifebuoy servo must not move.

Do not fly until step 5 passes.

## Wiring

| Pixhawk TELEM2 | Raspberry Pi 5 |
|---|---|
| pin 2, TX | pin 10, GPIO 15 (RXD) |
| pin 3, RX | pin 8, GPIO 14 (TXD) |
| pin 6, GND | pin 6, GND |
| pin 1, 5 V | leave unconnected |

- Power the Pi from its own 5 V 5 A supply. The Pixhawk cannot power a Pi.
- The release servo's signal goes to AUX OUT 1. The Pixhawk's servo rail has no power of its own, so give the servo a separate 5 V supply with a shared ground.
- Leave the servo unplugged for the volunteer part of the demo.

### GPS

A NEO-M8M works without changing the settings file. It forgets its own setup when the power goes off, and ArduPilot sends it again at every start.

- Plug the GPS wires (5 V, ground, TX, RX) into the Pixhawk's GPS socket. The GPS's TX goes to the Pixhawk's RX, and its RX to the Pixhawk's TX.
- If the module also has SDA and SCL wires, it has a compass. Plug those into the I2C socket.
- If it has no compass, buy a module that does. The Pixhawk has its own compass, but on a small drone it sits close to the battery wires, which disturb it. A wrong heading also sends the Pi's steering the wrong way.
- Mount it on a mast, arrow pointing forward, at least 10 cm from the battery and power wires and with a clear view of the sky.
- Outdoors, wait for "3D Fix" in Mission Planner before arming.

## Set up the Pixhawk

Shops sell this board as "PX4". Load ArduPilot Copter on it instead, because this code was written and tested for ArduPilot 4.7.3. The program stops if it finds PX4.

1. In Mission Planner, install Copter 4.7 for the **Pixhawk1** board. Some clones have a chip that uses only 1 MB of memory. If the install fails for that reason, use Pixhawk1-1M and check that the GRIP_ settings exist.
2. Load `pixhawk/aquawings.param`: Config, Full Parameter List, Load from file, Write. Restart, then do it once more.
3. Calibrate the accelerometer, compass, radio and speed controllers. Mission Planner has a page for each. Set up the battery monitor for your power module.
4. Propellers off, move each switch and check it against the table above.
5. With the lifebuoy off, set `GRIP_GRAB` (hold) and `GRIP_RELEASE` so the latch holds and lets go without straining the servo. The file starts at 1200 and 1800. If the latch works backwards, swap the two numbers. Set `GRIP_NEUTRAL` to the same number as `GRIP_GRAB`.
6. At the pool, draw a fence in Mission Planner that keeps the drone at least 10 m from the volunteer. The settings file adds a limit of 15 m high and 30 m from take-off.

The battery voltages in the file are starting values for a 4S 5200 mAh pack. Adjust them after the first flights.

## Set up the Raspberry Pi

In `sudo raspi-config`, under Interface Options, turn the serial login shell off and the serial port on. Then add this line to `/boot/firmware/config.txt` and restart:

```
dtparam=uart0=on
```

On a Pi 5 those pins are `/dev/ttyAMA0`. `/dev/serial0` can be a different connector.

```bash
cd flight
python -m venv --system-site-packages .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Run it

Start it inside `tmux`, so a Wi-Fi drop does not stop the program.

```bash
export PYTHONPATH=../detection

# Part 1, live volunteer. The Pi never steers.
python -m aquaflight.run --weights aquawings26s_ncnn_model --zoom 2

# Part 2, floating dummy and an empty pool.
python -m aquaflight.run --weights aquawings26s_ncnn_model --guide
```

Open the printed address on a phone on the same Wi-Fi. Give the camera's real angle with `--tilt` if it is not 40 degrees below the horizon. If you take off from ground above the water, add `--water-height`, for example `--water-height -0.5` for water half a metre lower.

Alarms, positions and button presses are saved in `flight.jsonl`.

The position is an estimate from the camera angle and the drone's height. By calculation, 1 degree of camera error moves it by about 0.4 m from 8 m up and 10 m away. GPS error of a few metres comes on top.

## First flights

1. Propellers off: start the program and check that the screen shows the mode, height and battery.
2. Over grass, without `--guide`: stand a dummy in view and compare its Maps position with where it is.
3. Over grass, with `--guide` and nobody nearby: put channel 5 on Guided, press "Needs help" and keep a thumb on the switch. Take over halfway and check that you have control.
4. Repeat over grass, and stop the Pi program halfway. The drone must stop and hover.
5. Only then fly over water.

## Tests

```bash
pip install pytest
python -m pytest
```

`tests/test_simulator.py` flies the real ArduPilot software in its simulator. The file explains how to get it. The dummy's place in the picture is calculated there, so those tests do not check the detector.
