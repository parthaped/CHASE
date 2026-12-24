# Measuring the Jetson: which language model, and everything at once

2026-12-24. The program is [`perception/jetson_bench.py`](../../perception/jetson_bench.py). **Nothing here has been
measured on the Jetson yet.** So far the program has only run on a laptop, with stand-ins for the server, the camera
and the models.

| Command | Question it answers |
|---|---|
| `weights` | Which YOLO weights are loaded, and do they cover the phone, keys, remote, wrench and bottle? |
| `models` | Nemotron 3 Nano 4B or Granite 4.0 H Micro: which reads requests better, how fast, in how much memory? |
| `load` | With speech to text, the language model, segmentation and the camera all running for 30 minutes: under 7.5 GB, 10 frames a second, a reply in under 2 s? |

## Commands, in order

Run them on the Jetson, from the repository's folder, in the Python environment where YOLO already works (Python 3.10
or later). If your files are elsewhere, change the paths. Do the `export` line in every new terminal.

**1. Try the program without any hardware.** It takes about 40 seconds and needs only numpy. Its numbers are made up.

```bash
python perception/jetson_bench.py --demo
```

**2. Say where the models live, and check that one environment has everything.** The last line must end in `True`.

```bash
export CHASE_MODELS=~/perception-env/models
```

```bash
python -c "import depthai, ultralytics, faster_whisper, torch; print(torch.__version__, torch.cuda.is_available())"
```

Speech to text may be the missing one:

```bash
python -m pip install faster-whisper==1.2.1
```

Run the check again after any install. On JetPack 6, pip can replace NVIDIA's PyTorch with one that cannot use the
graphics chip. [Ultralytics' Jetson page](https://docs.ultralytics.com/guides/nvidia-jetson/) has the right builds.

**3. Check the YOLO weights.**

```bash
python perception/jetson_bench.py weights
```

This looks for `yoloe-26s-seg.pt` in `CHASE_MODELS`, the file `detect.py` uses. If it is not there, the program lists
the weights it can see nearby and stops. To check the file you installed:

```bash
python perception/jetson_bench.py weights --weights ~/yolo26s-seg.pt
```

If that is plain `yolo26s-seg.pt`, expect **NO for keys and wrench**: it knows the 80 COCO classes, and those are not
among them. To fetch the open-vocabulary weights instead (needs the network once; Ultralytics also installs its CLIP
package and a text model):

```bash
python perception/jetson_bench.py weights --allow-download
```

**4. Get the two language models.** Granite is 1.94 GB, Nemotron 2.84 GB. Skip any you already have.

```bash
mkdir -p ~/models
```

```bash
wget -c -P ~/models https://huggingface.co/ibm-granite/granite-4.0-h-micro-GGUF/resolve/main/granite-4.0-h-micro-Q4_K_M.gguf
```

```bash
wget -c -P ~/models https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-GGUF/resolve/main/NVIDIA-Nemotron3-Nano-4B-Q4_K_M.gguf
```

**5. Look at the power mode.** The results depend on it, and the program records it. Requirement NR-1 is written for
the 25 W mode. Mode numbers differ between JetPack releases, so read them from this list before changing one.

```bash
sudo nvpmodel -q --verbose
```

**6. Compare the models.** First stop any language model server that is already running: the program starts its own,
one model at a time, and stops it again.

```bash
python perception/jetson_bench.py models --server-bin ~/llama.cpp/build/bin/llama-server --model nemotron=~/models/NVIDIA-Nemotron3-Nano-4B-Q4_K_M.gguf --model granite=~/models/granite-4.0-h-micro-Q4_K_M.gguf
```

**7. Try the full load for two minutes, with the camera plugged in.**

```bash
python perception/jetson_bench.py load --minutes 2 --server-bin ~/llama.cpp/build/bin/llama-server --model nemotron=~/models/NVIDIA-Nemotron3-Nano-4B-Q4_K_M.gguf
```

**8. Then the real run, 30 minutes.** Use whichever model won step 6. Ctrl-C ends it early and still reports.

```bash
python perception/jetson_bench.py load --server-bin ~/llama.cpp/build/bin/llama-server --model nemotron=~/models/NVIDIA-Nemotron3-Nano-4B-Q4_K_M.gguf
```

**With text to speech.** The repository has none yet. Without one, the reply target is reported as **NOT SHOWN**, with
the time left over for speech, unless it is already missed. Any command that writes a WAV file can be added. With Piper
(`pip install piper-tts`, then `python -m piper_tts.download_voices en_US-lessac-medium`):

```bash
python perception/jetson_bench.py load --server-bin ~/llama.cpp/build/bin/llama-server --model nemotron=~/models/NVIDIA-Nemotron3-Nano-4B-Q4_K_M.gguf --tts-cmd "python -m piper_tts -m en_US-lessac-medium -f {out} -- {text}"
```

Piper started this way loads its voice again for every reply, so this is slower than a Piper kept running.

Results go to `perception/out/jetson_bench/<date>_<command>/`, which git ignores: `results.json`, `log.csv` (one row a
second, `load` only) and the server's log. No camera picture is ever written. To keep a result, copy its
`results.json` into this folder.

If the camera is not found, Luxonis's USB rule may be missing:
[their USB guide](https://docs.luxonis.com/hardware/platform/deploy/usb-deployment-guide/) has the two lines to add.

## What is compared

There are 52 requests: the 32 of `command.py --self-test`, and 20 looser ones whose answers were written by hand before
any model saw them (`LOOSE` in the program). 43 go to the models. The 8 stops and the empty one are answered by
`command.py` first, as on the robot: **"stop" never goes through a language model**, and the model's menu has no stop
on it.

- **Right**: action and object both as expected.
- **Wrong but accepted**: a valid command, but not the one meant. The robot would have acted on it. This is the number to keep low.
- **Refused**: the robot would ask again.
- **+ command.py**: the same answers after the word list has checked them. If it read a whole command and the model
  says something else, the robot asks again. If it could not read the request, the model's answer stands.

`command.py` alone can already be scored, since it needs no Jetson. On the 20 looser requests it gets 5 right, 7 wrong
but accepted and 8 refused. For example, "My phone battery is nearly flat today" becomes *fetch the phone*.

Accuracy is graded on the first time through the list; the two repeats are only for steadier times.

## Settings, and where they come from

Read on 2026-12-24 from the [Nemotron GGUF card](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-GGUF) and its
[base model](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16), the
[Granite GGUF card](https://huggingface.co/ibm-granite/granite-4.0-h-micro-GGUF), and llama.cpp's
[server](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md) and
[grammar](https://github.com/ggml-org/llama.cpp/blob/master/grammars/README.md) pages.

| Setting | Why |
|---|---|
| `-ngl 999`, `-c 4096`, `-np 1` | all layers on the graphics chip, as Nemotron's card; one user, small context. The cards' own context sizes are far larger |
| `--reasoning off`, and `enable_thinking: false` in each request | Nemotron reasons by default; its template turns it off with this switch. Any answer that reasons anyway is counted and flagged |
| JSON schema in each request | only a menu action, with an object only where one belongs. The model never sees the schema, so the menu is also in the prompt |
| temperature 0 | same answer every time. Nemotron's card suggests 0.6 for tool calls (`--temperature 0.6` to try it); Granite's GGUF card names none |
| `--cache-ram 0` | the default lets old prompts take up to 8 GB of main memory, which is all this board has |
| `--ctx-checkpoints 4`, `--checkpoint-min-step 0` | both models are Mamba hybrids, which can reuse the fixed part of the prompt only from a checkpoint. "Reused" in the output shows whether it worked |

An older llama.cpp may not know the last flags. The program leaves out those it does not know and says so. Granite's
card was made with build b11798. IBM has since released Granite 4.1 and 4.2 at 3B; any GGUF can be added with another
`--model name=file`.

## Reading the result

- **Memory** is for the whole computer, not one program, because the Jetson's processor and graphics chip share it. The
  limit is 7.5 decimal GB (7,153 MiB). In binary units it would be 7,680 MiB, more than the board shows as fitted, so it
  could never fail. More than 100 MiB newly pushed to swap also counts as missed.
- **Frame rate** counts frames segmented, not frames delivered. Both the average and the slowest 10 seconds must reach 10.
- **Reply time** is judged at the 95th percentile, over requests that went through the model.
- **Not in any reply time:** the microphone, and the pause a live listener waits through to know that you have
  finished. The recordings in `perception/phrases/` are played straight in, so a real conversation will be slower. With
  `--tts-cmd`, the clock stops when the sound file is ready, not when the speaker starts.
- "Covered" in `weights` means the detector is told to look for that word. Whether it finds your keys needs a test with your keys.
- All parts except the language model run in one Python program. On the robot they may be separate, and use more memory.
