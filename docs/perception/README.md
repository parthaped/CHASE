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
| Grammar on 32 written requests | 32 of 32 as expected | `command.py --self-test` |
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

## 7. The arm: scripted first, then trained in simulation

The question asked was whether to let the arm train on the desk, or train it in simulation first. Neither, to start.
Reaching an object the camera sees needs no training: the camera gives the position, a one-time calibration turns it
into the arm's frame, inverse kinematics gives the joint angles. It can work on the first day and it shows what is
actually hard.

- If the scripted grasp reaches PR-7's 80 percent over 20 tries, nothing is trained.
- If it does not, the method that works on this arm is imitation learning in LeRobot (about 50 demonstrations, then
  an ACT policy). It needs a way to demonstrate: a leader arm (six more servos, not in the budget) or a gamepad.
- Reinforcement learning in simulation is the last choice for the arm: hobby-servo backlash and camera images carry
  over poorly from simulation.

### 2026-12-19: trained in simulation after all, and how much of it is real

Asked for directly on 2026-12-19: the arm's pick-and-place is trained in simulation (`perception/arm_rl.py`), on the
OAK-D Lite's own box as the first object. The method is a scripted path first, a policy that copies it (3,000 to
4,000 shown tries), then PPO on reward. The training simulation is fast because it has no contact: it moves the arm
by its geometry and decides **by a rule** whether the jaws have the box (the box is between them, they reach down
its sides, they are shut to its width). Its counts are the rule's counts.

The copied policy scored "picks up 87 %, sets down 39 %" by that rule. `perception/arm_physics.py` runs the same
policy on the SO-101's MuJoCo model with contact: position servos with the model file's gains and torque limit, a
free box with mass and friction, the jaws as solid shapes. The rule runs alongside, fed with this arm's joint
angles, exactly as `desk_panel.py` runs it on the real arm. Camera and joint-zero errors as in training, friction
0.6. Video: `grasp_rule_vs_contact.mp4`.

| What drives the arm | Boxes | Tries | Rule: picked up | Really lifted 12 mm | Rule: set down | Really set down within 15 mm, upright |
|---|---|---|---|---|---|---|
| copied policy (the "87 %") | random, as trained on (22 to 60 mm wide) | 100 | 81 % | **19 %** | 29 % | **7 %** |
| scripted path | random, as trained on | 100 | 87 % | 46 % | 56 % | 23 % |
| copied policy | the OAK-D Lite's box standing, 110 x 27 x 51 mm | 60 | 92 % | 77 % | 55 % | 52 % |
| scripted path | the OAK-D Lite's box standing | 60 | 85 % | 85 % | 85 % | 78 % |
| scripted path | the OAK-D Lite's box lying flat, 110 x 51 x 27 mm | 60 | 83 % | **0 %** | 82 % | **0 %** |
| run `box_3` after 65 rounds on reward | the OAK-D Lite's box standing | 60 | 97 % | 30 % | 42 % | 20 % |

So the 87 % is a false positive for the boxes it was trained on, and mostly real for the one box on the desk.

- **Width decides it.** Scripted path, random boxes: under 32 mm wide 21 of 22 rule pick-ups are real lifts; 32 to
  45 mm, 24 of 36; over 45 mm, 1 of 29. The moving jaw swings on a pivot: open to 57 mm its face stands about 40
  degrees off the box's side and squeezes a stiff box out towards the tips. The rule knows the gap, not the angle.
- **A finger that lands on the box** (the camera is off by 4 mm and 2.6 degrees at the median in these tries) presses
  it into the desk or shoves it. The rule counts a bump and lets the hand pass through.
- **Reward training learns the rule, not the grasp.** `box_3` went from the copied policy to 97 % by the rule while
  its real lifts fell to 30 % and it knocked the box over in 48 % of tries. It was stopped.
- Friction does not rescue it: scripted path on random boxes really lifts 35 %, 46 %, 58 % at friction 0.35, 0.6,
  1.0, with the rule at 87 % each time.

What the contact check itself leaves open: the box is rigid (card gives), friction is a guess, the fixed jaw is four
boxes measured from its mesh and the moving jaw is its convex hull, the servos are the model file's and not ours as
measured. Whether the real jaws hold a 50 mm box is not known until it is tried. The check can pick up and set down:
the scripted path really sets the standing box down in 78 % of tries (90 % of those it found a path for).

Lying flat the box was not lifted once in 60 tries while the rule counted 83 %. The cause is not separated: the
jaws are open to 51 mm, and a box 27 mm high leaves the fingertips at the desk.

What follows from it: the box stands on its long narrow side for the first real tries; the scripted path is the
better driver today; a policy is kept only on its contact-physics count; and reward training has to run against
contact, or against a rule that knows the jaw's angle and stops at a collision, before it is worth more hours.

### Training with contact (2026-12-19 and 20)

`perception/arm_contact.py` trains where a grasp only counts if it holds: every training arm is the MuJoCo model
with a free box, 256 of them stepped at once on the processor's threads (4 to 6 s a round of 16,384 decisions).
Picked up means the box is really in the hand and 12 mm off the desk; set down means it was picked up and now
stands upright and still within 15 mm of its place with the jaws open. What the policy sees and does is unchanged
(measured angles, its targets, the camera's one look at the box, the place, the time), so it runs in the panel.

- Boxes: the OAK-D Lite's box standing on its long narrow side and boxes near it (90 to 130 mm long, 24 to 32 wide,
  44 to 58 high, 40 to 90 g, friction 0.4 to 0.9). Wider boxes are left out: the jaws do not hold them.
- The gripper's servo is limited to 1.5 N m, as LeRobot's SO follower sets it on the real one (Max_Torque_Limit 500).
- Energy is the six servos' winding loss from the simulated torques, the squeeze included. It reads higher than the
  earlier holding-only model: about 45 J a try against 13 J.
- Order: the scripted path on 3,000 arms, only the tries that really set the box down kept (79 %); the policy
  copies those; then PPO on the true reward, a later run going on from the earlier one's policy (`--init`).

| Stage (measured without exploring, with camera and joint-zero errors) | Really set down | Really picked up |
|---|---|---|
| scripted path (480 tries on the OAK-D Lite's box; a path is found for 89 %) | 80 % | 81 % |
| policy copied from it (240 tries) | 10 % | 26 % |
| run `contact_1`, 150 rounds on the true reward (480 tries on the OAK-D Lite's box) | 63.5 % | 87 % |
| run `contact_3`, 530 rounds more (480 tries on the OAK-D Lite's box) | 80 % | 94 % |

`contact_3` on the OAK-D Lite's box: 4.5 s and 42 J at the median against the scripted path's 6.2 s and 61 J; the
box is knocked over in 3 % of tries against 6.5 %; with no camera or joint-zero error it sets down 89 %.

**The stop.** In training a try ends the moment the box stands in its place with the jaws open. On the arm
nothing announces that moment, and a policy left running disturbs the box (the one-arm check gave 61 % set down
instead of 80 %). So the arm tells from its own measured angles when it has let go: the jaws stood still, held
open by something the box's width while asked to close, and have since opened 8 mm wider than the box, two
decisions running (`arm_physics.Released`). The panel and the check stop the policy there and lift the hand away.

**Checked apart from the trainer** (`arm_physics.py`: one arm, fresh tries, the hand's retreat included; the
OAK-D Lite's box standing; no speed limit on the servos' goals, as in these runs' training):

| | Tries | Really picked up | Really set down | Knocked over |
|---|---|---|---|---|
| `contact_3`, friction 0.6, with errors | 100 | 96 % | 81 % | 3 % |
| `contact_4` (400 rounds more), friction 0.6, with errors | 100 | 99 % | 83 % | 3 % |
| the scripted path on the same 100 tries | 100 | 88 % | 85 % | 2 % |
| `contact_4`, friction 0.6, no errors | 60 | 97 % | 83 % | 3 % |
| `contact_4`, friction 0.35 | 60 | 97 % | 63 % | 0 % |
| `contact_4`, friction 1.0 | 60 | 97 % | 77 % | 13 % |
| `contact_3`, the box lying flat (51 mm wide) | 40 | 7.5 % | 0 % | 5 % |

`contact_4` by the trainer's own measure (480 tries on the OAK-D Lite's box): 88 % set down, 97.5 % picked up,
4.2 s, 41 J; the scripted path 80 %, 81 %, 6.2 s, 61 J.

The earlier table above was measured before the gripper's torque limit was put in. With it: copied policy on
random boxes 26 % really lifted and 10 % set down (rule: 80 % and 29 %); scripted path on random boxes 60 % and
36 % (rule: 86 % and 63 %); run `box_3` on the standing box 33 % and 22 % (rule: 95 % and 48 %); the box lying
flat 0 of 60 again. The conclusion does not change.

### The arm program's own limits (found 2026-12-20, before any physical run)

`arm_server.py` (through `arm_panel.py`'s `Core`) does two things the training above did not have:

- every servo's goal, the gripper's too, moves no faster than the speed limit: 30 deg/s in a run. The policy and
  the scripted path ask the arm joints for up to 34 deg/s and the gripper for 172 deg/s;
- every servo runs at Torque_Limit 500 of 1000, about 1.6 N m (the model's servos give 3.35).

With the speed limit in the check (`arm_physics.py --speed 30`):

| The OAK-D Lite's box standing, with errors | Tries | Really picked up | Really set down |
|---|---|---|---|
| `contact_4`, no limit | 100 | 99 % | 83 % |
| `contact_4`, 30 deg/s (gripper allowed four times that) | 40 | 82 % | 27 % |
| scripted path as it was, 30 deg/s | 60 | 22 % | 22 % |
| scripted path waiting for the jaws, 30 deg/s and 1.6 N m | 100 | 84 % | 81 % |

The scripted path went on to the next knot once the jaws had been asked to shut or open, not once they had done
it, so with jaws that take 1.5 s it lifted early and left early. It now waits until the gripper has stood still
for two readings (`grab_still` in `arm_rl.py`, set by the panel and the check); a path is found for 90 of the
100 tries and takes 8.2 s at the median. The half torque makes no difference to the result. The stand-in desk
drives its servos the same way now, and a stand-in run of the scripted path ended with the box 7 mm from its
place and let go.

The trainer's own many-arm measure agrees for the scripted path (`arm_contact.py eval --scripted --the-box
--speed 30`, 240 tries): a path for 91 %, 85 % really picked up, 81 % set down, 9.0 s and 70 J at the median.

The trained policy has to learn the slow jaws. Run `contact_5` (300 rounds under the limit, from `contact_4`,
`arm_contact.py train --speed 30 --init ...`) began at 0 % and ended at 80 % really picked up and 28 % set down
on the OAK-D Lite's box (480 tries). Run `contact_6` (400 rounds more) reached 70 % set down and 88 % picked up
by the trainer's measure, 5.1 s and 39 J against the scripted path's 83.5 %, 86 %, 8.8 s and 67 J.

| At 30 deg/s and 1.6 N m, the same tries for both (`arm_physics.py`) | Tries | Really picked up | Really set down | Knocked over |
|---|---|---|---|---|
| `contact_6`, joint zeros up to 0.86 deg off | 100 | 98 % | 81 % | 0 % |
| scripted path, joint zeros up to 0.86 deg off | 100 | 84 % | 81 % | 4 % |
| `contact_6`, joint zeros up to 2.6 deg off (`--zero-x 3`) | 60 | 85 % | 58 % | 5 % |
| scripted path, joint zeros up to 2.6 deg off | 60 | 70 % | 62 % | 5 % |

All 17 of `contact_6`'s misses in the first row stand upright 15 to 26 mm from the place.

Run `contact_7` (400 rounds with joint zeros up to 2.6 deg off, `--zero-x 3`): by the trainer's measure 75 % set
down and 93 % picked up on the OAK-D Lite's box, the scripted path 73 % and 78 % under the same errors. In the
one-arm check: zeros up to 0.86 deg, 100 of 100 picked up and 85 set down; zeros up to 2.6 deg, 93 of 100 picked up
and 57 set down against the scripted path's 79 and 73 on the same tries. It picks up more often than the scripted
path and sets down within 15 mm less often when the zeros are far off.

**In the stand-in panel no trained policy has passed.** `contact_6` failed 2 of 2 and `contact_7` 4 of 4 (the hand
goes to the box, hovers over it and does not come down), while the scripted path ran clean 3 of 3, one of them
in the same session on the box a policy had just failed on. The cause is not found: the same policy on the same stand-in arm with the same inputs succeeds in a
copy of the panel's run loop, at every decision rhythm tried; replaying a failed run's recorded joint readings
gives the targets the panel sent, so the policy and what it is shown are the same, and the difference is in how
the arm answered. Every run is now saved (`perception/out/runs/`: what it was given, and each step's joints as
read and as asked for), which is also the record a real run needs.

**Joint zeros.** The stand-in arm's zeros are 2.5, 3.0 and 3.5 deg off at shoulder lift, elbow and wrist, and the
twelve-point camera calibration found only part of that (1.65, 0.45 and 1.68 deg), leaving up to 2.5 deg: about
1 cm at the hand, which neither driver can see. In the stand-in the scripted path ran clean twice; `contact_6`
failed twice (once the box was not gripped, once the jaws shut on it and it stayed behind). Run `contact_7`
trains with zeros up to 2.6 deg off (`--zero-x 3`). A real arm's zeros are not known yet: how well the calibration
finds them decides which row of the table applies.

Until a policy has passed in the stand-in, **the scripted path is the driver for the first physical run**. The
panel starts on it, and on the real arm it refuses a policy whose `.json` in `perception/policies/` does not say
`"stand_in_passed": true`; none does. Videos with contact at the real limits, six tries each:
`pickup_scripted_real_limits.mp4` and `pickup_contact_7_real_limits.mp4`.

The panel: the Train tab starts `arm_contact.py` and shows its contact counts; the scripted path and a policy
trained with contact are predicted by one try with contact physics at the run's speed and torque limits
(`arm_physics.predict`); the stand-in desk of `--demo` is the same contact physics.

### First physical runs (2026-12-20): the box picked up and set down twice in ten tries

The scripted path on the real SO-101, the OAK-D Lite's box (110 x 27 x 51 mm) standing on its long narrow side,
torque 500 of 1000, 30 deg/s in a run. Every run's record is in `perception/out/runs/` (not in the repository).

| Try | What happened | Cause | Change |
|---|---|---|---|
| 1 | box swept 10 cm aside before the run began; arm then waited 17 s over the empty spot | in the ready pose the jaw tip is 57 mm up and the box top 49 mm; the elbow came to rest 2.1 deg short and the path wanted 0.7 deg | scripted start pose `HIGH` (jaw tips 135 mm up); a joint that is asked for, stopped, and within 3.4 deg counts as there |
| 2 | hand down at the box, then torque off | one false reading, "shoulder_lift 130 C", between readings of 34 C | `arm_server.py` reads a 20 C jump twice more and takes the coolest |
| 3 | jaw came down on the box, pushed it, pressed for 26 s | planned on a reading of 26.7 cm taken with the hand hanging over the box (the box was nearer); nothing stopped a blocked arm | scripted refuses a box beyond 24.5 cm; a run that neither moves nor arrives for 3 s ends and the arm goes back up; **Run is pressed with the arm turned aside** |
| 4, 6, 7 | stopped by the 3 s rule after 7 to 8 s, jaws still open | shoulder lift 5 deg short of its target each time, the jaw tip 28 mm above the desk in the model. Not explained | none yet |
| 5 | reached the box and closed, did not hold it; ran to the 30 s limit | not looked into | none yet |
| 8 | **picked up at 6.5 s, carried, set down at 12.9 s, box 13 mm from its place by the camera** | | the run then waited to the 30 s limit for the last point; it now ends once the arm is still there |
| 9 | came down beside the box and closed on nothing (jaws shut fully); the box barely moved | not explained; first try with the wider jaws (below) | none yet |
| 10 | **picked up, carried, set down, box 14 mm from its place by the camera**, 18.9 s | | |

After try 8 the jaws were given more room: the scripted path left the fixed jaw 8 mm clear of the box, less than the
real arm's error, and tries 4, 6 and 7 are best explained by that jaw landing on the box's top (the same box spot
failed at 18:53 and worked at 18:54). `arm_rl.CLEAR` and `SPREAD` (8 and 30 mm for training) are 14 and 44 mm in
`desk_panel.py`. Tries 9 and 10 ran with that.

The panel still logs a good run as "not finished": its verdict comes from the model's belief that the box is held,
which does not follow the wider jaws. The verdict should come from the camera (the box's place after the run).

So: 2 of 10, and 2 of 7 once the first three causes were removed. That is not a rate to quote for PR-7; it is the
first proof that camera calibration, box measurement and the scripted path close the loop on the real arm.

What the real arm taught that the simulation did not have:
- The servos stop short under the arm's weight (elbow 2 deg, shoulder lift up to 5 deg when stretched out). The stand-in's
  servos now stop short by the first of these (`desk_sim.SHORT`).
- The camera's reading of the box is wrong by centimetres while the hand hangs over it (stray depth points round the
  hand's outline). With the arm turned aside: 12 of 12 readings within 2 mm.
- A patch of bare desk nearest the camera reads 15 mm high; `find_box` ignores anything under 18 mm or beyond 34 cm.
- The folded rest pose lies outside the model's shoulder-lift range and outside the wrist's calibrated range: Ready pose
  now starts from it (it picks an order of joints that keeps the hand off the desk), Power on still needs the wrist
  held under 60 deg until the arm's own calibration is redone with the wrist swept fully.
- One serial glitch can read as 130 C.

### After the first runs: what was built for a series (2026-12-20, stand-in only so far)

Plan agreed with the user: (A) reliable with the camera overhead, 16 of 20 by the camera's verdict; (B) about 8 s a
run; (C) the camera low at the nose under the arm, with a printed ArUco marker on the gripper for calibration and
for the last centimetre; (D) the spoken request choosing the object. Built for A, in `desk_panel.py`:

- the band where a box can be picked up is drawn in the camera's picture (`PICK_R`, `PICK_ANG`);
- after a run the arm goes up and aside and the camera says where the box stands (`camera_verdict`): set down
  (within 30 mm of the place), moved, or not moved. This, not the model's belief, is a run's result;
- a servo that stops short gets what is missing added to its target, up to 4 deg, while the target stands still
  (`trim` in `run_plan`); the stand-in's servos stop short as the real ones did, and a run there fell from 22 s
  to 16 to 18 s;
- a box reading taken with the hand within 12 cm of the box never replaces one taken with the hand clear, and a
  run needs a clear reading from the last minute; the reading and the plan are thrown away after every run;
- the scripted path runs to its end (jaws open, hand up) before the arm goes back, and the way back is checked
  against the box just set down;
- every run gets a new place inside the band, so the next run picks the box up from where the last one left it.

Stand-in, nine runs chained without touching the box: 9 of 9 set down, 7 to 15 mm from the place by the camera
(10 to 12 mm in truth where compared), 16 to 18 s each; a box at 25 cm was refused as it should be. Not yet run
on the real arm.

First series on the real arm with that code (2026-12-20, 19:44 to 19:52, user pressing Run, box left where it
landed): **3 of 7 set down, 8, 7 and 6 mm from the place by the camera, 17 to 18 s each**. The other four were
stopped by the 3 s rule on the way down, every time with the model's jaw tip 29 mm above the desk and the shoulder
lift 1.5 to 3 deg short: a jaw resting on the box's top. The box was not moved in three of those and pushed 31 mm
in one; the pushes walked it out to 26 cm, where the panel refused to run, as it should. Nothing was knocked over,
the retreat cleared the box each time, the camera's verdict matched what happened, no false temperature reading.

So the arm's hand is still more than a centimetre from where the model puts it at the box, in some places and not
others (same radius and yaw worked once and failed once with the jaws the other way round). The correction for
servos that stop short did not cure it, so it is geometry: calibration, joint zeros or the jaw's own dimensions.
The next step is to measure the hand's real position with the camera (the marker on the gripper, brought forward
from stage C) and fit the error, not to widen the jaws again.

### Camera moved to the side, white desk under a lamp (2026-12-20, late)

The user moved the camera to look at the arm from the side (59 cm up, 54 cm to the arm's right) and asked for a
way round a plain white desk. New calibration there: 15 points, 4.5 mm rms. What the kept pictures showed:

- The white desk is not noise to the depth camera: where it has depth (about half of it) it read a steady 20 to
  40 mm below the desk, which is a depth factor, not the surface. `desk_fit` found 0.9654 from the white desk as it
  was, and the box's top then read 55 mm for 51.
- What broke was the view: from the side the camera sees a side of the box as well as its top, and the top-face
  method took both for the top (104 x 78 mm for 110 x 27; standing and lying swapped from picture to picture).
- The lamp gives the box a hard black shadow, so the colour picture alone does not find the box: both a darkness
  outline and the detector's own outline (YOLOE-26s-seg) took box and shadow as one. `perception/box_outline.py`
  is that attempt, kept but not used.

Built: `fit_solid` in `desk_panel.py` lays the known box, as a solid, into the depth points on it (top and sides,
any of its three sides up, top face required to be covered), on the median of the last three depth pictures. On
the kept pictures it gave the same answer in every one (within 2 mm and 2 deg, 5 mm rms) and its outline lies on
the box in the picture. The stand-in still passes with it (2 of 2 chained runs). Not yet tried in a real run: the
camera was moved again before that, so the calibration has to be made again first.

How a run is done now: `desk_panel.py --open`; box 18 to 24 cm from the base's origin (14 to 20 cm from the turret's
centre), within 30 deg of straight ahead; arm turned aside; Power on; Pick and place, Scripted path, a passing
prediction; Run. A hand at the 12 V switch.

Not done: twenty tries for a rate; why tries 4 to 7 failed; any trained policy on the real arm (none has passed the
stand-in); the real box's friction.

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
