# Drowning detection

This finds people in water from the drone's camera, follows each one, and raises an alarm when somebody stops moving normally. A person then checks the alarm. The code never drops the lifebuoy by itself.

## How it decides

A YOLO model finds the people. Then `aquawatch/distress.py` watches how each person moves over about 6 seconds and looks for three patterns:

| Pattern | What it sees | Alarm after |
|---|---|---|
| struggling | stays in one place while bobbing or thrashing | 8 seconds |
| motionless | stays in one place and barely moves | 12 seconds |
| vanished | was in open water, then disappeared | 5 seconds |

Each person keeps one number and raises one alarm, even if they disappear in splashing for up to a second or the tracker loses them and finds them again.

Someone hidden behind a float can look "vanished". Someone treading water or floating on their back can look the same as someone in trouble, so expect false alarms. The times and limits are starting guesses, all listed in `Settings`. Tune them on your own videos.

## Run it

```bash
cd detection
pip install -r requirements.txt
python -m aquawatch.run --weights best.pt --source pool.mp4 --save marked.mp4
```

`best.pt` stands for whichever trained model you use, such as `aquawings26s.pt`.

Use `--steady` when the camera is fixed to something. Alarms go to `alarms.jsonl`.

To try it without installing anything, open `try_on_video.ipynb` in Google Colab, then choose the model file and a video.

### River floods

```bash
python -m aquawatch.run --weights aquawings26s.pt --source river.mp4 --save marked.mp4 --flood
```

A person carried by a flood keeps moving, so the three patterns above can miss them. With `--flood`, anyone the camera sees for about 2 seconds raises an alarm. That includes people on boats, roofs and dry ground, because the model does not check whether someone is in the water. Leave it off for the pool demo.

### Live, with the alarm screen

On the drone's Raspberry Pi:

```bash
python -m aquawatch.run --weights best_ncnn_model --source picamera --screen 8000
```

`picamera` needs the `picamera2` package that comes with Raspberry Pi OS. If you use a virtual environment, create it with `--system-site-packages`. For a USB camera, use `--source 0`.

From about 13 m away, add `--zoom 2`. By calculation, a head is then about 15 pixels wide in the 640-pixel picture the model sees, instead of 8. The view is about 8.5 m wide instead of 17 m. Film your practice videos with the same height, distance, angle and zoom.

It prints a web address with a random code in it. Replace `<this computer's address>` with the Pi's address (`hostname -I` shows it) and open the page on a phone or laptop on the same Wi-Fi. When an alarm comes up, press "Needs help" or "Person is safe". The answers are saved in `alarms.answers.jsonl`. "Needs help" only records the answer. The pilot still drops the lifebuoy with the switch.

If the picture freezes or the Wi-Fi drops, the page says so. Keep a lifeguard watching the pool at all times, because this is a demo and not a safety system.

## The trained model

`aquawings26s.pt` is YOLO26s trained for 3 rounds on 5,465 pictures: 2,765 crops of swimmers filmed from drones (SeaDronesSee) and 2,700 COCO photos, most of them of people in or near water. It finds people. It does not recognise drowning by itself, which is the job of the rules above.

People found at the default settings, on pictures kept out of training:

| Test | Standard YOLO26s | Trained |
|---|---|---|
| Swimmers seen from a drone (1,000 people) | 43% | 90% |
| Real flood photos (87 people in 30 photos) | 94% | 92% |
| COCO photos in or near water (514 people) | 75% | 74% |

On 18 flood photos without people, the trained model drew 5 wrong boxes in 4 photos. The standard one drew 3 in 2.

Most of the flood photos were taken from the ground and show people wading, and the 87 people were marked by hand for this test. Very few show only a head above the water. There is no test yet on drone video of a person in a river flood.

The model is not stored in this repository.

## Train it

You don't need an account or a key. Open `training/train_detector.ipynb` in Google Colab with a GPU to train for longer. At the end you download `best.pt` and a Raspberry Pi version (NCNN).

To train on your own computer:

```bash
cd training
python prepare_data.py dataset
python train.py dataset
```

## Measure it

Film volunteers acting out drowning in a pool, with a lifeguard present. Film normal swimming too. Use different clips for tuning and for scoring. Run each scoring clip, save its alarms under the clip's name, and write down the real start and end times:

```bash
python -m aquawatch.run --weights best.pt --source pool_01.mp4 --alarms results/pool_01.jsonl
python -m aquawatch.evaluate --truth truth.csv --alarms results
```

This prints how many acted drownings it caught, how long it took and how many false alarms came per hour. `aquawatch/evaluate.py` shows the format of `truth.csv`.

## Tests

```bash
pip install pytest
python -m pytest
```

They use made-up movement, so they check the logic and say nothing about accuracy on real people.

## Licences

Ultralytics YOLO is AGPL-3.0. A closed-source product needs their paid licence or a different model. The swimmer pictures come from SeaDronesSee, through the CC0 copy `dronefreak/SeaDronesSee` on Hugging Face. The other pictures come from COCO, whose labels are CC BY 4.0. COCO's photos are from Flickr and keep their own licences.
