"""Record the test phrases in your own voice, one at a time, for voice_test.py.

    ~/perception-env/Scripts/python perception/voice_record.py --speaker me
    ~/perception-env/Scripts/python perception/voice_record.py --speaker me_far --from p05     # again from across the room, starting at p05

Each phrase is shown; press ENTER, say it, and the recording stops by itself after SECONDS. It is played back as a
loudness figure only (nothing is sent anywhere, nothing is transcribed here). R then ENTER records the phrase again,
S skips it, Q stops. Files go to perception/phrases/recorded/<speaker>/pNN.wav: 16 kHz, one channel.

Say them as you would to the robot: your normal voice, from where you would stand. A second set from 3 m away, and
one with the television on, tell more than three clean ones.
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import voice  # noqa: E402

SECONDS = 4.0


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--speaker", required=True, help="a short name for this set of recordings: letters, digits, underscores")
    ap.add_argument("--from", dest="first", default="p01")
    ap.add_argument("--device", default=None, help="microphone number or name, if not the default (python -m sounddevice lists them)")
    a = ap.parse_args()
    if not a.speaker.replace("_", "").isalnum():
        print("The speaker name may hold only letters, digits and underscores.")
        return 1
    with open(os.path.join(HERE, "phrases", "phrases.json"), encoding="utf-8") as f:
        phrases = json.load(f)["phrases"]
    folder = os.path.join(HERE, "phrases", "recorded", a.speaker)
    device = int(a.device) if a.device and a.device.isdigit() else a.device
    for p in phrases:
        if p["id"] < a.first:
            continue
        while True:
            ans = input(f"\n{p['id']}:  \"{p['text']}\"\n   ENTER then speak ({SECONDS:g} s)   S skip   Q stop: ").strip().lower()
            if ans == "q":
                return 0
            if ans == "s":
                break
            x = voice.record(SECONDS, device)
            loud = float(np.abs(x).max())
            note = "  TOO QUIET: is this the right microphone?" if loud < 0.03 else "  CLIPPED: move back or turn the microphone down" if loud > 0.98 else ""
            print(f"   recorded; loudest sample {loud:.2f} of 1{note}")
            if input("   ENTER keeps it, R records it again: ").strip().lower() != "r":
                voice.write_wav(os.path.join(folder, p["id"] + ".wav"), x)
                break
    print(f"\nDone. Recordings are in {folder}. Now run voice_test.py --only recorded")
    return 0


if __name__ == "__main__":
    sys.exit(main())
