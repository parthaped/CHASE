"""Speech to text, offline, behind one call, so the candidate models can be compared on the same recordings.

    engine                     model                                   runtime
    moonshine-tiny             Moonshine Tiny (27 M parameters)        moonshine-voice (its own ONNX runtime; the same wheel exists for Windows and for Jetson's aarch64)
    moonshine-base             Moonshine Base (62 M)                   "
    moonshine-tiny-streaming   Moonshine Tiny Streaming (34 M)         "
    moonshine-small-streaming  Moonshine Small Streaming               "
    whisper-tiny.en            OpenAI Whisper tiny.en (39 M)           faster-whisper (CTranslate2), 8-bit weights, CPU
    whisper-base.en            OpenAI Whisper base.en (74 M)           "

    from voice import Voice
    v = Voice("moonshine-base")                    # loads once; models are read from MODELS, outside the repo
    text, seconds = v.transcribe(samples)          # samples: one channel, 16 kHz, floats from -1 to 1
    text, seconds = v.transcribe_file("x.wav")

Models are downloaded on first use into MODELS (~/perception-env/models unless CHASE_MODELS says
otherwise): Moonshine's from download.moonshine.ai, Whisper's from Hugging Face (Systran/faster-whisper-*). After
that nothing here needs a network.

    ~/perception-env/Scripts/python perception/voice.py --listen 4              # 4 s from the microphone -> text -> command
    ~/perception-env/Scripts/python perception/voice.py perception/phrases/synthetic/zira/p01.wav
"""
import os
import sys
import time
import wave
from pathlib import Path

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
MODELS = os.environ.get("CHASE_MODELS", os.path.join(os.path.dirname(os.path.dirname(sys.executable)), "models"))
ENGINES = ("moonshine-tiny", "moonshine-base", "moonshine-tiny-streaming", "moonshine-small-streaming", "whisper-tiny.en", "whisper-base.en")
RATE = 16000


def read_wav(path):
    """A 16-bit WAV file as floats from -1 to 1, one channel, 16 kHz (resampled by linear interpolation if it is not)."""
    with wave.open(str(path), "rb") as w:
        if w.getsampwidth() != 2:
            raise ValueError(f"{path}: 16-bit WAV files only")
        x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
        if w.getnchannels() > 1:
            x = x.reshape(-1, w.getnchannels()).mean(1)
        rate = w.getframerate()
    if rate != RATE:
        x = np.interp(np.arange(0, len(x), rate / RATE), np.arange(len(x)), x).astype(np.float32)
    return x


def write_wav(path, x):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())


def folder_mb(path):
    return sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file()) / 1e6


class Voice:
    def __init__(self, engine="moonshine-base", keyterms=None):
        if engine not in ENGINES:
            raise ValueError(f"engine must be one of {ENGINES}")
        self.engine = engine
        t0 = time.perf_counter()
        if engine.startswith("moonshine"):
            from moonshine_voice import ModelArch, get_model_for_language
            from moonshine_voice.transcriber import Transcriber
            arch = {"tiny": ModelArch.TINY, "base": ModelArch.BASE, "tiny-streaming": ModelArch.TINY_STREAMING,
                    "small-streaming": ModelArch.SMALL_STREAMING}[engine[len("moonshine-"):]]
            path, arch = get_model_for_language("en", arch, cache_root=Path(MODELS) / "moonshine")
            self.t = Transcriber(path, arch)
            if keyterms:
                self.t.set_keyterms(list(keyterms))
            self.model_mb = folder_mb(path)
        else:
            from faster_whisper import WhisperModel
            name = engine[len("whisper-"):]
            root = os.path.join(MODELS, "whisper")
            self.t = WhisperModel(name, device="cpu", compute_type="int8", download_root=root)
            self.model_mb = folder_mb(os.path.join(root, f"models--Systran--faster-whisper-{name}"))
        self.load_s = time.perf_counter() - t0

    def transcribe(self, samples):
        """(text, seconds it took)."""
        x = np.asarray(samples, np.float32)
        t0 = time.perf_counter()
        if self.engine.startswith("moonshine"):
            text = " ".join(line.text.strip() for line in self.t.transcribe_without_streaming(x.tolist(), RATE).lines)
        else:
            segments, _ = self.t.transcribe(x, language="en", beam_size=5, condition_on_previous_text=False)
            text = " ".join(s.text.strip() for s in segments)
        return text.strip(), time.perf_counter() - t0

    def transcribe_file(self, path):
        return self.transcribe(read_wav(path))


def record(seconds, device=None):
    """`seconds` from the microphone, 16 kHz, one channel."""
    import sounddevice as sd
    x = sd.rec(int(seconds * RATE), samplerate=RATE, channels=1, dtype="float32", device=device)
    sd.wait()
    return x[:, 0]


def main():
    import argparse
    import json
    import command
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("wav", nargs="?", help="a WAV file to transcribe")
    ap.add_argument("--engine", default="moonshine-base", choices=ENGINES)
    ap.add_argument("--listen", type=float, default=None, help="record this many seconds from the microphone instead")
    a = ap.parse_args()
    v = Voice(a.engine)
    print(f"{a.engine}: loaded in {v.load_s:.1f} s, {v.model_mb:.0f} MB on disk")
    if a.listen:
        print(f"Speak now ({a.listen:g} s) ...", flush=True)
        x = record(a.listen)
        print(f"heard: loudest sample {np.abs(x).max():.2f} of 1")
    else:
        x = read_wav(a.wav)
    text, s = v.transcribe(x)
    c = command.parse(text)
    print(f"text: {text!r}   ({s * 1000:.0f} ms for {len(x) / RATE:.1f} s of sound)")
    print(json.dumps(dict(action=c.action, thing=c.thing, skills=c.skills, why=c.why)))


if __name__ == "__main__":
    main()
