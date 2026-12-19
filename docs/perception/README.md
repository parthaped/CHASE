# CHASE: from a spoken request to a walk command and a grasp target

2026-12-12. The code is in [`perception/`](../../perception/README.md). Nothing under `sim/capstan` was edited, the
walk was not retrained, and no policy of any kind was trained. Nothing was bought.

The fetch demonstration in `sim/capstan` steers by the body's position from the simulator and is told where the
bottle is. This layer replaces both: words in, a walk command and a grasp target out, from a camera image.

```
"bring me my medicine" -> speech to text -> {fetch, bottle}
colour image -> detector -> box        depth image + box -> position in metres
position -> forward / sideways / turn speed to the trained walk kbr_trote2_1r   (simulated: done)
position -> camera-to-arm calibration -> joint angles for the SO-101            (desk: written, not yet run)
```

## 1. What was chosen

| Part | Choice | Why, in one line |
|---|---|---|
| Speech to text | Whisper tiny.en (39 M parameters, MIT), through faster-whisper on the processor or whisper_trt on the graphics chip | the only small model that kept every command right with noise added; NVIDIA publishes its speed on the Orin Nano |
| Request to command | a fixed grammar (`command.py`), no language model | five actions and six objects; a wrong guess moves a 17 kg machine, so what does not fit is refused |
| Detector | YOLOE-26s, open vocabulary, on the Jetson | finds the bottle by name out to 3.5 m in the rendered views; knows keys and wrench by name, which the 80 COCO classes do not have |
| Detector on the camera's own chip | none for now; YOLO11n (COCO) is the only kind Luxonis documents there | open-vocabulary models are listed by Luxonis for the newer RVC4 chip only |
| Position | median of the near depth inside the middle of the box, through the camera's own calibration | no training, and the depth is computed on the camera |
| Walk to the object | speed commands to `kbr_trote2_1r`: turn to search, walk to a point square to the table edge, straight in, stand | the walk takes speed commands as trained; nothing else was needed |
| Arm | scripted: position, calibration, inverse kinematics. No learning yet | see section 7 |

Two of these differ from what the project wrote down before, and are the team's to accept or not:

- `docs/README.md` and `docs/compute-host-selection.md` put detection on the OAK-D's own chip (YOLO11n or v8n) to
  save Jetson memory. The pick here runs on the Jetson, because the model that knows all five objects is not
  documented for that chip. The way back to the earlier plan is to fine-tune a small fixed-class model on our own
  pictures of the five objects and convert it for the camera. That needs a labelled set of pictures, and was not done.
- FR-15 asks for a language model constrained to the skill menu. The grammar here covers the menu's fetch, find, come,
  stop and release without one. The language model goes behind the same function later; the grammar is then what it
  is checked against and what works with no network.

## 2. What is tested, in one table

| Test | Result | With what |
|---|---|---|
| Grammar on 28 written requests | 28 of 28 as expected | `command.py --self-test` |
| Speech to command, chosen model | 60 of 60 clean, 60 of 60 with noise, 59 of 60 with a room's echo; 0.26 to 0.29 s a phrase | two synthetic voices, this laptop's processor |
| Open-vocabulary detector, bottle at 0.5 to 3.5 m | found in 24 of 24 views in tiles, 19 of 24 on the whole frame; no false boxes | rendered views |
| Fixed-class detector (COCO), same views | found in 3 of 24 on the whole frame, 7 of 24 in tiles | rendered views |
| Simulated fetch, pretrained detector | arrived in 24 of 24 rooms, touched nothing; off by 13 mm along, 9 mm across, 1.6 degrees (medians); no wrong detection in 2,440 frames; picked the bottle up in 13 | 24 random rooms, non-ideal drive |
| Simulated fetch, true box from the simulator | arrived in 30 of 30, touched nothing; off by 15 mm along, 8 mm across, 1.4 degrees; picked the bottle up in 21 | 30 random rooms, non-ideal drive |
| Real OAK-D Lite | colour and depth arrive at 15 frames a second; its own calibration says 68.8 and 72.9 degrees and 75.0 mm, against Luxonis's 69, 73 and 75. No object measured yet; one false "keys" on the arm's gripper | the camera lying on a table, on a USB 2 speed link |
| Camera-to-arm calibration solver | jaw ends 1.9 mm (median) and 4.6 mm (worst) from the object | made-up points with 3 mm of camera noise; no hardware |
| Arm reaching an object the camera sees | not run | waits on the desk set-up, section 9 |

The numbers behind each line are in this folder: `results_voice.json`, `results_detect_sim.json`,
`results_sim_model_typical.json`, `results_sim_model_typical_scale2.json`, `results_sim_oracle_typical.json`.

## 3. Voice

### Candidates, from their own pages (read 2026-12-12)

| Model | Parameters | Size on disk | LibriSpeech test-clean word error | On the Jetson Orin Nano | Licence |
|---|---|---|---|---|---|
| Whisper tiny.en | 39 M | 75.5 MB (CTranslate2), 32 to 78 MB (whisper.cpp) | 5.6 % | 20 s of speech in 0.64 s (whisper_trt), 0.85 s (faster-whisper), 1.74 s (original) | MIT |
| Whisper base.en | 74 M | 145 MB, 60 to 148 MB | 4.2 % | 0.86 s (whisper_trt), 2.55 s (original) | MIT |
| Whisper small.en | 244 M | 484 MB | 3.1 % | not stated | MIT |
| Vosk small-en-us-0.15 | not stated | 40 MB, about 300 MB of memory | 9.85 % | not stated; processor only | Apache 2.0 |
| Moonshine Tiny | 27.1 M | 28 MB quantized, 109 MB float | 4.52 % | not stated | MIT |
| Moonshine Base | 61.5 M | 63 MB quantized, 247 MB float | 3.23 % | not stated | MIT |
| Moonshine Tiny Streaming | 34 M | not stated | 4.49 % (paper), 4.83 % (as shipped) | not stated | MIT |

Sources: [Whisper](https://github.com/openai/whisper) and its [paper, tables 8 and 9](https://arxiv.org/pdf/2212.04356);
[whisper_trt, NVIDIA's Orin Nano timings](https://github.com/NVIDIA-AI-IOT/whisper_trt);
[faster-whisper](https://github.com/SYSTRAN/faster-whisper) and the
[tiny.en](https://huggingface.co/Systran/faster-whisper-tiny.en/tree/main) and
[base.en](https://huggingface.co/Systran/faster-whisper-base.en/tree/main) files;
[whisper.cpp files](https://huggingface.co/ggerganov/whisper.cpp/tree/main);
[Vosk models](https://alphacephei.com/vosk/models);
[Moonshine paper, tables 2 and 3](https://arxiv.org/html/2410.15608),
[Moonshine models](https://moonshine-voice.readthedocs.io/en/latest/models/available-models/) and
[accuracy](https://moonshine-voice.readthedocs.io/en/latest/models/accuracy/).
NVIDIA Riva is not a candidate: release 2.24.0 dropped the Jetson Orin
([release notes](https://docs.nvidia.com/deeplearning/riva/user-guide/docs/release-notes.html)).
On the Jetson, the CTranslate2 wheel that faster-whisper uses is processor-only; the graphics chip needs a build from
source ([CTranslate2 installation](https://opennmt.net/CTranslate2/installation.html)) or whisper_trt.

On paper Moonshine has the lowest error for its size, and that was the first pick. The test changed it.

### Test on recorded phrases

`perception/phrases/phrases.json` holds 30 requests, each with the command it must become; three are sentences the
robot must refuse. They were spoken by Windows' two built-in voices (60 recordings, 2.0 s each on average) and given to
each model three ways: as recorded, with noise added at 10 dB below the speech, and with a made-up room's echo
(0.5 s) plus noise at 15 dB. A command counts as right only if both the action and the object are right, or the
sentence is refused when it should be. All on this laptop's processor, no graphics chip.

| Model | Size | As recorded: word error, commands | With noise | With echo | Time a phrase |
|---|---|---|---|---|---|
| Moonshine Tiny | 44 MB | 2.2 %, 60/60 | 21.1 %, 50/60 | 13.2 %, 50/60 | 0.28 s |
| Moonshine Base | 141 MB | 1.8 %, 60/60 | 27.6 %, 54/60 | 12.7 %, 55/60 | 0.34 s |
| Moonshine Tiny Streaming | 45 MB | 1.3 %, 60/60 | 6.1 %, 58/60 | 11.4 %, 52/60 | 0.27 s |
| Moonshine Small Streaming | 142 MB | 3.1 %, 60/60 | 5.7 %, 60/60 | 4.8 %, 57/60 | 0.46 to 0.50 s; one phrase with echo took 157 s |
| **Whisper tiny.en** (faster-whisper, 8-bit) | 78 MB | 3.1 %, 60/60 | 5.3 %, 60/60 | 5.3 %, 59/60 | 0.26 to 0.29 s |
| Whisper base.en (faster-whisper, 8-bit) | 148 MB | 1.8 %, 60/60 | 6.1 %, 59/60 | 5.7 %, 59/60 | 0.51 s |

Vosk was compared on paper only: its own page gives it about twice the word error of the others.

Every model gets every command right in silence. They differ once the sound is spoiled, and a walking robot's
microphone hears motors. Whisper tiny.en lost one command in 180 ("Got it" heard as "Got him", with echo). Whisper
base.en is no better here and takes twice as long. The small Moonshine models turn "wrench" into "ranch" and "stop"
into "stuck" under noise. Moonshine Small Streaming holds up, but once took 157 s over a two-second phrase, which
a robot cannot have. So: **Whisper tiny.en**, with base.en as the step up if real voices need it.

In the grammar, "stop" is matched first and anywhere in the sentence, and a request that names no known object is
refused with a reason the robot can say back.

Limits of this test: the voices are synthetic and the noise and echo are made up. It ranks the models; it does not
say how any of them does on a person in a room with the dog walking. `voice_record.py` records a real voice saying
the same phrases, and `voice_test.py` then scores those too. Not built: the wake word (FR-14), the spoken
confirmation (FR-16), the microphone on the robot.

## 4. Objects

### Fixed classes against open vocabulary, from their own pages (read 2026-12-12)

The five objects of FR-7 are phone, keys, TV remote, 10 mm wrench and water bottle. COCO, the 80 classes nearly every
fixed-class detector is trained on, has bottle, cup, remote and cell phone. It has no keys and no wrench
([COCO classes](https://docs.ultralytics.com/datasets/detect/coco/)).

| Model | Kind | Licence | Weights | Accuracy as published | Jetson Orin Nano | The camera's own chip (RVC2) |
|---|---|---|---|---|---|---|
| YOLO11n | fixed, COCO | AGPL-3.0 | 5.6 MB | COCO mAP 39.5 | not stated for 11n | 12.8 frames/s at 640, 28.1 at 416 |
| YOLOv8n | fixed, COCO | AGPL-3.0 | 6.5 MB | 37.3 | not stated | 14.3 at 640, 31.3 at 416 |
| YOLO26n / 26s | fixed, COCO | AGPL-3.0 | 5.3 / 20.0 MB | 40.9 / 48.6 | Orin Nano Super, TensorRT 16-bit, 640: 4.57 / 7.17 ms a frame | not stated |
| YOLOv6n | fixed, COCO | GPL-3.0 | 4.7 M parameters | 37.5 | not stated | 29.3 at 640, 65.5 at 416 |
| YOLOX-s | fixed, COCO | Apache-2.0 | 9.0 M parameters | 40.5 | not stated | not stated |
| YOLO-World S | open vocabulary | GPL-3.0 / AGPL-3.0 | 25.9 MB + a 354 MB text model | LVIS AP 26.2 | not stated | Luxonis lists it for RVC4 only |
| **YOLOE-26s** | open vocabulary | AGPL-3.0 | 31 MB + a 254 MB text model | LVIS AP 30.8 | "n and s scales run on edge GPUs such as Jetson", no figure | Luxonis lists YOLOE for RVC4 only |
| OWL-ViT B/32 | open vocabulary | Apache-2.0 | 613 MB | LVIS AP 19.3 | NanoOWL: "TBD" for the Orin Nano | not stated |
| OWLv2 B/16 | open vocabulary | Apache-2.0 | 620 MB | LVIS AP 43.9 | not stated | not stated |
| Grounding DINO tiny | open vocabulary | Apache-2.0 | 689 MB | COCO zero-shot 48.4 | not stated | not stated |

Sources: [YOLO11](https://docs.ultralytics.com/models/yolo11/), [YOLOv8](https://docs.ultralytics.com/models/yolov8/),
[YOLO26](https://docs.ultralytics.com/models/yolo26/),
[Ultralytics on the Jetson](https://docs.ultralytics.com/guides/nvidia-jetson/),
[YOLOE](https://docs.ultralytics.com/models/yoloe/), [YOLO-World](https://docs.ultralytics.com/models/yolo-world/),
[YOLOv6](https://github.com/meituan/YOLOv6), [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX),
[OWL-ViT](https://github.com/google-research/scenic/tree/main/scenic/projects/owl_vit),
[NanoOWL](https://github.com/NVIDIA-AI-IOT/nanoowl), [Grounding DINO](https://github.com/IDEA-Research/GroundingDINO),
[Luxonis RVC2 frame rates](https://docs.luxonis.com/hardware/platform/rvc/rvc2/),
Luxonis's [YOLO-World](https://models.luxonis.com/luxonis/yolo-world-l/6684e96f-11fc-4d92-8657-12a5fd8e532a) and
[YOLOE](https://models.luxonis.com/luxonis/yoloe-v8-l/bf1bab48-547d-4220-9978-cc5cbbc317fb) cards (RVC4 only),
[the Ultralytics licence](https://www.ultralytics.com/license).

The Ultralytics Jetson page tests an Orin Nano Super developer kit, which is the board the project plans to borrow.
The 7.17 ms is for YOLO26s. YOLOE-26s is the same family with a mask output and a text-matched class output; its own
Jetson time is not published and was not measured.

### Test on rendered views

The simulated dog was stood 0.5 to 3.5 m from the fetch scene's bottle (40 mm across, 90 mm tall), square on and 30
degrees to either side, 24 views in all. "Whole": the frame scaled to the detector's 640 pixel input. "Tiles": the
frame cut into overlapping 640 pixel tiles at full size, plus the whole frame. "One tile": a single 640 pixel tile
round where the object is expected, which is what following an object already seen costs.

| Detector | Image | Whole frame | Tiles | One tile | Time, whole / tiles / one tile (laptop processor) |
|---|---|---|---|---|---|
| YOLOE-26s, open vocabulary | 1024 x 768 | 19 of 24; every view out to 2.5 m | 24 of 24 | 24 of 24 | 120 / 688 / 144 ms |
| YOLOE-26s, open vocabulary | 2048 x 1536 | 19 of 24; misses from 2.0 m | 24 of 24 | 21 of 24 | 137 / 2023 / 167 ms |
| YOLO11n, COCO | 1024 x 768 | 3 of 24; only at 0.5 m | 7 of 24 | 9 of 24 | 40 / 224 / 49 ms |
| YOLO11n, COCO | 2048 x 1536 | 3 of 24 | 9 of 24 | 6 of 24 | 60 / 665 / 46 ms |

No detector drew a box that was not the bottle. The fixed-class model does not take the scene's bottle, a plain
orange cylinder with a white cap, for a COCO "bottle" beyond arm's length; the open-vocabulary model, asked for
"a pill bottle", does. The rendered bottle is not a photograph, so this is weak evidence about real bottles and
strong evidence about one thing only: a detector asked by name is less tied to what its training pictures looked like.

The pick is **YOLOE-26s on the Jetson**. What it costs: a 254 MB text model is needed once, to turn the object
names into the model's classes; after that the names are fixed in the exported model and the text model is not
loaded on the robot. No accuracy is published for keys or a wrench, and none was measured here.

The fallback, and the only model kind with published speed on the camera's own chip, is YOLO11n: bottle, cup, remote
and phone as shipped; keys and wrench only after training on our own pictures.

Licence: both come through Ultralytics under AGPL-3.0, which asks that the whole work using them be published under
AGPL-3.0. The repository is public; its licence is the team's decision. `detect.py` keeps the detector behind one
class so that an Apache-licensed one (YOLOX-s, OWL) can replace it.

### The OAK-D Lite, from Luxonis (read 2026-12-12)

| | Luxonis states | This camera reports |
|---|---|---|
| Colour camera | IMX214, 4208 x 3120, rolling shutter; field of view 69 degrees across, 54 up and down, 81 corner to corner | 68.8 degrees across |
| Stereo pair | two OV7251, 640 x 480, global shutter; 73 across, 58 up and down, 86 corner to corner; 75 mm apart | 72.9 degrees; 75.0 mm |
| Depth | focal length in pixels x 75 mm / disparity; 96 disparities searched, 191 with extended disparity | |
| Nearest depth | about 0.2 m with extended disparity, about 0.4 m without (0.17 and 0.34 m by the formula) | nearest valid depth seen: 0.36 m |
| Accuracy | under 2 % of the distance below 3 m, under 4 % from 3 to 6 m, under 6 % from 6 to 8 m | not measured yet |
| Processor | RVC2 (Myriad X), 1.4 TOPS for neural networks; depth is computed on the camera | |
| Power | 2.5 to 3 W, up to 5 W with a network, depth and the encoder all running | |
| Motion sensor | BMI270, 6-axis | |
| Price | USD 269 on the Luxonis shop; the project's is already owned | |

Sources: [product page](https://docs.luxonis.com/hardware/products/OAK-D%20Lite),
[depth accuracy](https://docs.luxonis.com/hardware/platform/depth/depth-accuracy/),
[configuring stereo depth](https://docs.luxonis.com/hardware/platform/depth/configuring-stereo-depth/),
[RVC2](https://docs.luxonis.com/hardware/platform/rvc/rvc2/),
[IMX214](https://docs.luxonis.com/hardware/sensors/IMX214), [OV7251](https://docs.luxonis.com/hardware/sensors/OV7251),
[USB guide](https://docs.luxonis.com/hardware/platform/deploy/usb-deployment-guide/),
[shop](https://shop.luxonis.com/products/oak-d-lite-1).

Two things on those pages do not agree with each other. The product page gives accuracy as 2 % under 4 m, 4 % from 4
to 7 m and 6 % from 7 to 10 m, but its link points at the figures for a different stereo resolution; the depth
accuracy page gives the figures in the table for the Lite by name, and those are used. The product page's "ideal
range 0.8 to 12 m" reads like text for the larger OAK-D.

At the distances that matter here the stated bound is 20 mm at 1 m, 40 mm at 2 m and 60 mm at 3 m.

The camera was plugged in and run on 2026-12-12 (`oak.py --snap`, `see.py`): colour at 1024 x 768 with depth aligned
to it, 15 frames a second as asked for, its factory calibration read. The link came up at USB 2 speed; IR-3 asks for
USB 3, so the port or the cable needs a look. On this laptop's processor a frame took 131 ms through YOLOE-26s and
48 ms through YOLO11n.

It was not yet set up as a test: the camera lay on a table and none of the five objects was in front of it. One
thing it did show. With the SO-101's gripper and its cables 0.37 m away, the open-vocabulary detector called the
gripper "a bunch of keys" in 6 frames of 6, at a score of 0.25. The simulated runs accept anything above 0.15 and saw
no false box in a clean rendered room. The size check would not have stopped this one either: the box was about
0.16 by 0.20 m, inside the 0.225 m allowed for keys. A real room needs a higher bar for each object, set from real
pictures of it, and a tighter size for each.

## 5. Position from depth

A detection box holds the object and whatever is behind and around it. `locate.py` takes the middle half of the box,
drops pixels with no depth, and takes the median of the pixels within 60 mm of the nearest tenth: the nearest real
surface in the box. That depth and the box's centre go through the camera's calibration to a point in metres, and
half the object's thickness is added to move from its front face to its middle. A detection whose size in metres
does not fit the object is thrown out.

In the simulation the depth image is spoiled the way a stereo pair spoils it (error growing with the square of the
distance, nothing nearer than 0.34 m, shadows beside near edges, holes). With that, the robot's belief of where the
bottle is, at the moment it stands in front of it, is off on the floor by 14 mm (median) and 33 mm at worst when the
box is the true one, and by 23 mm and 55 mm with the pretrained detector's boxes. Its height comes out 25 to 40 mm
too high: from a lens below the table top, the table's edge hides the foot of the bottle, so the middle of the box
sits above the middle of the bottle.

Not measured: position error with the real camera. `see.py --thing bottle --truth 0.60` is the tape-measure test.

## 6. Simulation

`sim_camera.py` gives the head camera already on the dog's model the OAK-D Lite's field of view and stereo-like
depth. `sim_fetch.py` is the fetch scene with the robot given only: its camera's two images ten times a second, each
acted on 0.1 s late; a gyro's turn rate with noise and a bias; and the speeds it asked the walk for. It is not given
its position, the object's position, or its own speed. The simulator's truth is used to score the run afterwards.

The dog turns on the spot until it has seen the object in 3 of 5 frames, walks to a point square in front of the
table edge it finds in the depth image under the object, walks straight in, and stands. If the object stands too far
in from the side of the table the dog first came to, it walks round to a side it can reach from. The walk is
`kbr_trote2_1r` on the non-ideal drive and world ("typical"), as the walk itself was judged.

With the pretrained detector, until the object is seen the whole image is searched whole and in four overlapping
tiles, five frames a second, acted on 0.3 s late. Once it is followed, one 640 pixel tile round where it is believed
to be is looked at, ten frames a second.

![The simulated dog walks to the bottle from its camera's images](sim_fetch.jpg)

[sim_fetch.mp4](sim_fetch.mp4): one run in the demonstration's own room, pretrained detector, final code: stood 6 mm and 10 mm off the mark and picked the bottle up. Left, the room; right,
what the camera gives (colour with the detection, and depth).

Each trial is a new room: the table somewhere along the back wall, the bottle somewhere along its near edge, the dog
1.3 to 3 m away, up to 50 degrees to either side, facing any way. "Arrived" means standing within 50 mm along and
across of the ideal standing point (nose 100 mm short of the table edge, bottle dead ahead) and within 10 degrees,
having touched nothing but the floor. Then the arm picks the bottle up from where the robot believes it is.

| Detector | Rooms | Arrived | Touched something | Off along the approach, mm | Off across, mm | Heading off, degrees | Belief of the bottle's place off by, mm | Time to standing, s | Picked up |
|---|---|---|---|---|---|---|---|---|---|
| pretrained YOLOE-26s, colour image 1024 x 768 | 24 | 24 | 0 | 13 / 26 / 36 | 9 / 29 / 45 | 1.6 / 2.2 / 2.3 | 23 / 39 / 55 | 15.4 / 20.9 | 13 |
| the same, colour image 2048 x 1536, before the corner check [1] | 24 | 23 | 1 | 13 / 33 / 47 | 15 / 39 / 45 | 1.4 / 2.4 / 2.9 | 27 / 45 / 71 | 15.6 / 20.9 | 6 |
| true box from the simulator | 30 | 30 | 0 | 15 / 31 / 36 | 8 / 16 / 25 | 1.4 / 2.8 / 3.5 | 14 / 28 / 33 | 10.5 / 20.2 | 21 |

Three figures in each cell: median / 90th percentile / worst, over the rooms that arrived.
[1] An earlier batch with the colour image at twice the size (13 detector passes a searched frame instead of 5). Its
one miss was a room with the bottle near the table's corner, approached from the diagonal: the line fitted to the
table edge ran across the corner, and the dog stood skew and touched the table top. Two of the first 30 true-box
rooms failed the same way. `find_edge` now checks for a corner and keeps the face under the object; that room run
again arrived, and both batches above it in the table are after the check.

What the trials say:

- **Arriving works.** Every room, with either detector, once the corner check was in; nothing but the floor was
  touched; the dog never fell. The pretrained detector drew no box on anything but the bottle in 2,440 frames, and
  found it out to the trials' 3 m.
- **The finer image buys nothing here.** Twice the size cost 2.2 times the detector passes (9,678 against 4,392)
  and arrived no more often. The working size is the default.
- **How far off.** About 15 mm along and 10 mm across, 36 and 45 mm at worst. With the true box the dog stops short
  in 27 rooms of 30, by 15 mm in the middle. The likely cause, not proven: it assumes the walk gave the speed it was
  asked for, and the walk gives a little less.
- **The last stretch is blind.** The bottle leaves the picture when the lens is 0.26 m from it with the true box
  (0.29 at most), and the pretrained detector loses it earlier, at 0.31 m (0.54 at most), as the top of the picture
  cuts it. From there the dog stands on what it remembers.
- **Picking up from memory is not good enough.** The arm was sent to where the robot believed the bottle was: 21
  of 30 with the true box, 13 of 24 with the pretrained detector (6 of 24 in the earlier batch). Going by which
  rooms failed, the jaws need the position to roughly 15 mm, and the remembered one is off by 14 to 23 mm in the
  middle. Which errors the scripted pick forgives was not mapped. In simulation this layer gets the dog there;
  grasping needs the object in view from where the dog stands (a tilted or wrist camera): section 9, item 11.
- A run takes 10 s (true box) to 15 s (pretrained) to standing in the middle, 21 s at worst, of which the search
  turn is 6 to 9 s.

What the simulation does not have: a real room's look (the detector sees a clean rendered picture), blur from the
camera's rolling shutter while the head bobs, plain walls that give a stereo pair no depth, the 20 to 40 mm between
the colour lens and the left lens, people walking through, and any object but the bottle.

## 7. The arm: scripted first, learning only if that fails

The question asked was whether to let the arm train on the desk, or train it in simulation first. Neither, to start.
Reaching an object the camera sees needs no training: the camera gives the position, a one-time calibration turns it
into the arm's frame, inverse kinematics gives the joint angles. It can work on the first day and it shows what is
actually hard.

- If the scripted grasp reaches PR-7's 80 percent over 20 tries, nothing is trained.
- If it does not, the method that works on this arm is imitation learning in LeRobot (about 50 demonstrations, then
  an ACT policy). It needs a way to demonstrate: a leader arm (six more servos, not in the budget) or a gamepad.
- Reinforcement learning in simulation is the last choice for the arm: hobby-servo backlash and camera images carry
  over poorly from simulation.

### The calibration between camera and arm

Three things have to be known. The camera's own geometry comes from the factory and is read from the camera. Where
the camera is relative to the arm's base (six numbers) and how far the arm's joint zeros are off (the arm's
calibration centres each joint by eye) have to be found.

`desk_calibrate.py` finds them together. The arm is unpowered and moved by hand. The tip of the fixed jaw is rested
on twelve or more points spread over the working patch, some well above the desk; at each, the tip is clicked in the
camera's picture and the joint readings are taken. Least squares gives the camera's pose and the zero errors of
shoulder lift, elbow and wrist flex, held near zero unless the points say otherwise. Leftovers under about 8 mm a
point are fit for a reach test. Neither camera nor arm base may move afterwards. A printed checkerboard on the
gripper would do the same job with less clicking and is the fallback.

On made-up points with 3 mm of camera noise, the jaw then ends 1.9 mm (median) and 4.6 mm (worst) from the object;
without solving for the joint zeros, 4.2 and 11.1 mm.

On the dog, the camera sits on the nose and the arm on the back, both bolted to the body, so the pose comes from the
drawing and the same touch-point routine trims it once after assembly.

### What the arm can reach, from its model

By inverse kinematics on the SO-101's model file (`arm_model.py`): a side grasp with level jaws (for the bottle and
the cup) is possible 0.30 to 0.44 m in front of the arm's base, 20 to 120 mm above it. A grasp from above (phone,
keys, remote, wrench) is possible 0.12 to 0.32 m out, up to 60 mm above the base. Objects have to be put inside
those zones for the desk test; `desk_reach.py --look` says whether one is.

### The rules the desk programs keep

From `docs/arm-assembly`: the 12 V supply is switched off and on after every arm calibration before anything powers
the arm; the first move is one joint at a time at low torque; every move is limited in speed and torque and stays
inside the calibrated ranges; a hand stays on the switch. `desk_reach.py` shows where it will go and waits for
ENTER before each move, and has a `--look` mode that powers nothing.

## 8. What it costs

Money: nothing was bought and nothing needs buying. The OAK-D Lite (USD 269 at today's list price) and a microphone
are owned; the Jetson is on the loan request. Every model chosen is free to use. The desk test needs a tripod or a
stack of books.

Compute on the Jetson Orin Nano Super. Nothing here was run on a Jetson: these are the makers' figures beside what
this laptop's processor measured.

| Part | Published for the Orin Nano | Measured on this laptop (processor only) | The project's memory budget |
|---|---|---|---|
| Whisper tiny.en | 20 s of speech in 0.64 s (whisper_trt) or 0.85 s (faster-whisper) | 0.26 to 0.29 s for a 2 s request; about 0.14 GB of memory | 0.5 GB set aside for Whisper small |
| YOLOE-26s | 7.17 ms a frame for YOLO26s, TensorRT 16-bit, 640 input; none for YOLOE itself | 120 to 170 ms a pass | 0.2 GB set aside for YOLO11n; this model's weights are about five times the size |
| Depth | computed on the camera, no Jetson time | | |
| Grammar, position, walk commands | | well under 1 ms a frame | |

Following an object is one detector pass a frame, ten frames a second. Searching is 5 passes a frame (the whole
image and four tiles), five frames a second. In the 24 simulated rooms that came to 180 passes a room on average.
FR-9 asks for ten frames a second; whether the Jetson gives that while
the language model, speech and the walk also run is a measurement for the week the Jetson arrives. PR-11 allows 2 s
from the end of speech to the spoken confirmation; speech to text looks like a quarter of that or less.

## 9. Not verified, and what it waits on

Waits on the camera on the desk (the person at the desk, about an hour):

1. Position against a tape measure, at five distances from 0.4 to 2 m: `see.py --thing bottle --truth <metres>`.
2. Both detectors on the real five objects: `see.py`. No real object has been in front of the camera yet.
3. Depth steadiness and holes on our own desk and floor.
4. The camera on a USB 3 port and cable (it came up at USB 2 speed).

Waits on the camera and the arm on the desk together:

5. `desk_calibrate.py`, then `desk_reach.py --look`, `--point`, `--grasp --trials 20` for each object. None of the
   three programs that talk to the arm (`arm_server.py`, `armlink.py`, `desk_reach.py`) has moved the real arm; the
   first run is theirs to debug, one joint at a time. `arm_panel.py` must be closed first: it holds the serial port.
6. The grasp rate that decides whether anything is trained for the arm (section 7).

Waits on a real voice and a microphone:

7. The same phrases in a person's voice, near and across the room: `voice_record.py`, then `voice_test.py`.

Waits on the Jetson:

8. Time and memory of Whisper tiny.en and YOLOE-26s (TensorRT) on it, alone and with everything else running.
9. Exporting YOLOE-26s with the object names fixed, and its frame rate at the tile sizes used here.

Waits on the built dog:

10. The whole loop on the real walk: the camera bobbing on a walking body, motor noise in the microphone, the
    camera-to-arm pose after assembly, the stand transition's shift.
11. The last stretch. The lens is level and 0.5 m up; an object on a 0.6 m table leaves the picture 0.25 to 0.6 m
    before the dog stops, and stereo depth ends at 0.34 m. The dog covers that stretch on memory. The requirements
    put the camera on a pan and tilt head; a tilt of 20 to 30 degrees upward, or a camera on the wrist, would keep
    the object in view to the end.

Known weak points, not fixed here:

- The robot assumes the walk gave the speed it was asked for. That is where the consistent stop a little short of
  the mark comes from. Leg odometry from the joint encoders would remove most of it.
- The side grasp's zone is narrow (0.30 to 0.44 m in front of the arm's base). Letting the jaws tilt would widen it.
- Only the bottle exists in the simulated scene. Phone, keys, remote and wrench are in the grammar and the
  detector's word list and have never been in front of either a simulated or a real camera.
- Wake word, spoken confirmation, people detection (FR-9's other half) and identity are outside this task.
