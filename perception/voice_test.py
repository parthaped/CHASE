"""Test the speech-to-text candidates on the recorded phrases: what they heard, and whether it became the right command.

Every WAV file under perception/phrases/synthetic/<voice>/ and perception/phrases/recorded/<speaker>/ named after a
phrase in phrases.json (p01.wav ...) is run through each engine, three ways:

    clean    as recorded
    noisy    with steady broadband noise added, 10 dB below the speech (a fan, a television in the next room)
    room     as heard across a room: the speech smeared by a 0.5 s reverberation, plus noise 15 dB below it

The noise and the reverberation are made here from random numbers, the same every run. They are a stand-in for a real
room and a real microphone on a walking robot, not a measurement of one.

Reported for each engine and condition:
    word error rate        words wrong (changed, missing or extra) over words spoken, after lower-casing and dropping
                           punctuation: what the model's documentation quotes for LibriSpeech
    commands right         share of phrases whose transcript command.parse() turns into the action and object meant,
                           including refusing the three sentences that are not commands: the number that matters here
    time                   seconds per phrase on this computer, and that over the phrase's length

    ~/perception-env/Scripts/python perception/voice_test.py
    ~/perception-env/Scripts/python perception/voice_test.py --engines moonshine-base whisper-base.en --only recorded
"""
import argparse
import glob
import json
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import command  # noqa: E402
import voice  # noqa: E402

NUMBERS = {"10": "ten", "1": "one", "2": "two"}


def words(text):
    t = re.sub(r"[^a-z0-9' ]+", " ", text.lower().replace("’", "'"))
    t = t.replace("millimetre", "millimeter").replace("t v", "tv").replace("okay", "ok")
    return [NUMBERS.get(w, w) for w in t.split()]


def edits(ref, hyp):
    """Word-level edit distance."""
    d = np.arange(len(hyp) + 1)
    for i, r in enumerate(ref, 1):
        prev, d[0] = d[0], i
        for j, h in enumerate(hyp, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (r != h))
    return int(d[len(hyp)])


def degrade(x, how, rng):
    if how == "clean":
        return x
    level = np.sqrt(np.mean(x[np.abs(x) > 0.02] ** 2)) if np.any(np.abs(x) > 0.02) else 0.05     # the speech's loudness, pauses left out
    if how == "room":
        n = int(0.5 * voice.RATE)
        tail = rng.normal(size=n) * 10 ** (-3.0 * np.arange(n) / n)          # dies away by 60 dB in 0.5 s
        tail[0] = 0.0
        tail *= 0.9 / np.sqrt(np.sum(tail ** 2))                             # nearly as much reverberant sound as direct: the far side of a room
        x = x + np.convolve(x, tail)[:len(x)]
    snr = 10.0 if how == "noisy" else 15.0
    noise = rng.normal(size=len(x) + 4000)
    noise = np.convolve(noise, np.ones(8) / 8.0, mode="same")[2000:2000 + len(x)]      # most of its power below 1 kHz, like a fan
    noise *= level * 10 ** (-snr / 20.0) / np.sqrt(np.mean(noise ** 2))
    y = x + noise
    return (y / max(1.0, np.abs(y).max())).astype(np.float32)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--engines", nargs="+", default=list(voice.ENGINES), choices=voice.ENGINES)
    ap.add_argument("--only", default=None, choices=("synthetic", "recorded"))
    ap.add_argument("--out", default=os.path.join(ROOT, "docs", "perception", "results_voice.json"))
    a = ap.parse_args()
    with open(os.path.join(HERE, "phrases", "phrases.json"), encoding="utf-8") as f:
        phrases = {p["id"]: p for p in json.load(f)["phrases"]}
    files = []
    for kind in ("synthetic", "recorded"):
        if a.only in (None, kind):
            for path in sorted(glob.glob(os.path.join(HERE, "phrases", kind, "*", "p*.wav"))):
                pid = os.path.splitext(os.path.basename(path))[0]
                if pid in phrases:
                    files.append((kind, os.path.basename(os.path.dirname(path)), pid, path))
    if not files:
        print("No recordings found under perception/phrases/.")
        return 1
    audio = {path: voice.read_wav(path) for *_, path in files}
    speakers = sorted({(k, s) for k, s, _, _ in files})
    print(f"{len(files)} recordings: " + ", ".join(f"{s} ({k})" for k, s in speakers))
    results, rows = [], []
    for engine in a.engines:
        v = voice.Voice(engine)
        v.transcribe(np.zeros(voice.RATE, np.float32))                      # the first call is slow in every runtime: not timed
        for how in ("clean", "noisy", "room"):
            for kind in sorted({k for k, _ in speakers}):
                rng = np.random.default_rng(7)
                e = n = right = 0
                times, lengths, misses = [], [], []
                for k, speaker, pid, path in files:
                    if k != kind:
                        continue
                    p = phrases[pid]
                    x = degrade(audio[path], how, rng)
                    text, s = v.transcribe(x)
                    ref, hyp = words(p["text"]), words(text)
                    e += edits(ref, hyp)
                    n += len(ref)
                    c = command.parse(text)
                    good = (c.action, c.thing) == (p["action"], p["thing"])
                    right += good
                    times.append(s)
                    lengths.append(len(x) / voice.RATE)
                    if not good:
                        misses.append(dict(id=pid, speaker=speaker, said=p["text"], heard=text, became=[c.action, c.thing]))
                    results.append(dict(engine=engine, condition=how, kind=kind, speaker=speaker, id=pid, heard=text, command_right=bool(good), seconds=round(s, 3)))
                count = len(times)
                row = dict(engine=engine, condition=how, recordings=kind, phrases=count, word_error_rate=round(e / n, 4), commands_right=right,
                           commands_right_share=round(right / count, 3), seconds_per_phrase_mean=round(float(np.mean(times)), 3),
                           seconds_per_phrase_worst=round(float(np.max(times)), 3), time_over_speech=round(float(np.sum(times) / np.sum(lengths)), 3),
                           model_mb=round(v.model_mb, 1), load_s=round(v.load_s, 2), misses=misses)
                rows.append(row)
                print(f"{engine:26s} {how:6s} {kind:9s} WER {100 * row['word_error_rate']:5.1f} %   commands {right:2d}/{count}   "
                      f"{1000 * row['seconds_per_phrase_mean']:5.0f} ms a phrase ({row['time_over_speech']:.2f} of real time)   {row['model_mb']:.0f} MB", flush=True)
        del v
    import platform
    out = dict(what="perception/voice_test.py: speech-to-text candidates on the phrases of perception/phrases/phrases.json",
               computer=f"{platform.processor()}, CPU only", date=time.strftime("%Y-%m-%d"),
               note="synthetic: Windows' built-in voices, in silence, then degraded by made-up noise and reverberation; not a person, not a real room",
               summary=rows, every_phrase=results)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print("wrote", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
