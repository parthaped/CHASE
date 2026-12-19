# CHASE CAD

The whole robot is drawn as code. Nothing here has been printed, wound or loaded.

| File | What it is |
|---|---|
| [capstan_dog.py](capstan_dog.py) | the dog: body, four legs, twelve capstan (rope) drives with their motors, driver boards, bearings, drums and rope, the knee springs, and every part the robot carries. It draws the solids, checks the rope-drive arithmetic, sweeps the legs for clashes, test fits the carried parts, weighs everything and exports |
| [solids.py](solids.py) | the solid-geometry helpers it uses (prisms, cylinders, hulls, transforms, mass properties) on manifold3d and shapely |
| [stl/capstan_dog_knees_back/](stl/capstan_dog_knees_back/) | what it writes: `summary.json` (dimensions, ratios, masses, clearances, fit and clash checks) and `assembly/`, the assembled dog as one mesh per kind of part (printed frame, sectors, drums, rope, motors, boards, bearings, steel, aluminium, springs, skins, silicone feet). The meshes are not yet split into files to print |

```bash
.venv/Scripts/python cad/capstan_dog.py            # about 15 minutes; --quick for coarse sweeps
```

It also writes the meshes the MuJoCo model loads, to `sim/capstan/assets/dog_knees_back/`. Lengths are millimetres; x forward, y left, z up.

## The design

**Drive.** Each joint is a capstan drive: a 9.1 mm motor drum winds 1 mm rope round a large printed drum sector, with a tensioner at each end of the sector. No gears.

| | abduction | hip | knee |
|---|---|---|---|
| ratio, on the rope's centre line | 12:1 | 21:1 | 21:1 |
| large drum groove radius | 61.8 mm | 108.6 mm | 108.6 mm |
| ropes side by side | 2 | 1 | 1 |
| sector travel | 60° | 105° | 108° |
| peak torque as designed | 14.5 N·m | 25.4 N·m | 25.4 N·m |
| speed with no load | 18.8 rad/s | 10.8 rad/s | 10.8 rad/s |

The ratio is taken on the rope's centre line: the rope's own thickness adds to both drums, and ignoring it would give 13.6:1 where 12:1 is meant.

**Motor and driver.** TYI 5008 outrunner rewound by hand from 335 KV to 90 KV, as Aaed Musa does for [CARA 2.0](https://www.aaedmusa.com/projects/cara2): 58.3 mm across, 38.2 mm long, 160 g, USD 18.50, 1.274 N·m at stall by his measurement. Its continuous torque (0.45 N·m) is our guess. One MKS XDrive Mini behind every motor.

**Rope.** Mastrant-M 1 mm (1.3 mm across) with a Dyneema DM20 core. DM20 is the low-creep grade; a rope that creeps would need retensioning for ever, so ordinary Dyneema and SK99 are ruled out. It breaks at 981 N. At hip and knee one rope a direction is loaded to 3.5 times under that, where we set 5 (inside the maker's rated work load); abduction has two side by side, 6.9 times. 8.8 m for the robot.

**Leg.** Thigh 230 mm, shank 270 mm, a 31 mm silicone ball foot on a printed core. The hip's sector is the top of the thigh. The knee's sector turns free on the same axis and carries a 48 mm crank; a rod beside the thigh joins it to the shank, so the knee motor sits at the hip and the shank stays light. The knee motor therefore sets the shank's angle to the body, and the hip motor holds the knee's torque as well as its own. One steel extension spring behind each shank (3 mm wire, 4.5 N/mm) pulls over a round heel with a 28 mm lever and carries part of the standing load. All four knees point back.

**Where the drives go**, after Aaed Musa's [CARA](https://www.aaedmusa.com/projects/cara): at each corner a carriage holds that leg's hip and knee motors side by side with their boards; the carriage turns on a fore-and-aft axis for abduction (±30°), driven from the core in the middle of the body. Nothing but thigh, rod and shank hangs below the body. One leg with its three joints weighs 2.69 kg.

**Body.** A core between the two pairs of carriages holds the battery (6S3P 21700, laid across), the Jetson and the safety microcontroller; lids rise over each pair of hips; a plain rounded nose pod holds the camera behind a dark band, the speaker and the microphones. The arm stands on a printed seat at the front of the back, a hollow tub on the front beam that ends at the nose plate; the e-stop sits on the back over the hind legs, and the plate over the core in the middle is left free for a carried load. There is no face: a head with eyes on a machine looked uncanny. Standing envelope 1035 × 401 mm.

**Checked by the script:** the rope fits every drum over its travel with its anchors and tensioners; all eleven carried parts (battery, Jetson, safety MCU, camera, speaker, microphones, arm base, e-stop and the rest) fit and touch nothing; standing and crouched poses are clear. Open: 52 of 1,008 extreme leg poses touch, each a front thigh folded up against the body at the far end of the hip's travel. The walk, the hop and the fetch run never go there; the hip limit or the skin has to change before a build.

**Not drawn:** the helical grooves, screws and inserts (a mass allowance stands in for them), cables, the silicone foot mould, the arm (the simulation adds it).

Loads on every part are checked by hand formulas in [../sim/capstan/capstan_loads.py](../sim/capstan/capstan_loads.py).
