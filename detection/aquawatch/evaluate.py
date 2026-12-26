"""Score alarms against what really happened, so the pitch numbers are real.

    python -m aquawatch.evaluate --truth truth.csv --alarms results/

truth.csv has one row per acted drowning, plus one row with empty start and end for
every clip where nobody drowns:

    clip,duration_s,start_s,end_s
    pool_01,90,32,61
    pool_02,120,,

results/ holds one alarm file per clip, named pool_01.jsonl, pool_02.jsonl and so on.
"""

import argparse
import csv
import json
from pathlib import Path


def score(truth_rows, alarms_by_clip, grace_s=5.0):
    """grace_s: an alarm this soon after the event ended still counts."""
    events, durations = {}, {}
    for row in truth_rows:
        durations[row["clip"]] = float(row["duration_s"])
        events.setdefault(row["clip"], [])
        if row["start_s"]:
            events[row["clip"]].append((float(row["start_s"]), float(row["end_s"])))

    caught, false_alarms, delays, total = 0, 0, [], 0
    for clip, spans in events.items():
        times = sorted(a["time_s"] for a in alarms_by_clip[clip])
        total += len(spans)
        for start, end in spans:
            hits = [t for t in times if start <= t <= end + grace_s]
            if hits:
                caught += 1
                delays.append(hits[0] - start)
        false_alarms += sum(not any(s <= t <= e + grace_s for s, e in spans) for t in times)
    hours = sum(durations.values()) / 3600
    return {
        "drownings": total,
        "caught": caught,
        "caught_percent": round(100 * caught / total, 1) if total else None,
        "average_seconds_to_alarm": round(sum(delays) / len(delays), 1) if delays else None,
        "false_alarms": false_alarms,
        "false_alarms_per_hour": round(false_alarms / hours, 1) if hours else None,
        "minutes_of_video": round(hours * 60, 1),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--truth", required=True)
    parser.add_argument("--alarms", required=True)
    args = parser.parse_args()
    with open(args.truth, newline="") as f:
        rows = list(csv.DictReader(f))
    alarms = {}
    for clip in {row["clip"] for row in rows}:
        path = Path(args.alarms) / f"{clip}.jsonl"
        if not path.exists():
            raise SystemExit(f"Missing {path}. Run the detector on that clip first.")
        alarms[clip] = [json.loads(line) for line in path.read_text().splitlines() if line]
    print(json.dumps(score(rows, alarms), indent=2))


if __name__ == "__main__":
    main()
