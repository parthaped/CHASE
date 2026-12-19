"""The everyday objects CHASE is asked for, under every name a person or a detector uses for them.

One table for the three parts that need it: the grammar that reads a spoken request (the spoken names), the detector
(the class name a fixed-class detector trained on COCO gives it, if it has one, and the phrases an open-vocabulary
detector is prompted with), and the position estimate (how thick the object is along the line of sight, so the point
the depth image gives, which is on its near surface, can be moved to its middle).

The five of requirement FR-7 come first; the cup is there because every fixed-class detector knows it.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Thing:
    name: str                 # the one name the rest of the program uses
    spoken: tuple             # what people say, longest first; matched as whole words
    coco: str                 # its class in the 80 COCO classes, or "" if it has none
    prompts: tuple            # what an open-vocabulary detector is asked to look for
    thick_m: float            # its size along the line of sight when it stands or lies as it usually does
    size_m: tuple             # (smallest, largest) outside dimension, to throw out detections of the wrong size


THINGS = (
    Thing("bottle", ("water bottle", "pill bottle", "medicine bottle", "medicine", "pills", "bottle", "water"), "bottle",
          ("a water bottle", "a pill bottle"), 0.06, (0.03, 0.32)),
    Thing("phone", ("cell phone", "mobile phone", "smartphone", "cellphone", "phone", "mobile"), "cell phone",
          ("a smartphone", "a cell phone"), 0.01, (0.05, 0.20)),
    Thing("keys", ("car keys", "house keys", "key ring", "keyring", "keys", "key"), "",
          ("a bunch of keys", "a key ring"), 0.01, (0.03, 0.15)),
    Thing("remote", ("tv remote", "television remote", "remote control", "remote", "clicker"), "remote",
          ("a TV remote control",), 0.02, (0.03, 0.26)),
    Thing("wrench", ("ten millimeter wrench", "ten millimetre wrench", "10 mm wrench", "10 millimeter wrench", "10mm wrench", "wrench", "spanner"), "",
          ("a wrench", "a spanner"), 0.006, (0.01, 0.20)),
    Thing("cup", ("coffee cup", "coffee mug", "cup", "mug"), "cup",
          ("a cup", "a mug"), 0.08, (0.05, 0.15)),
)
BY_NAME = {t.name: t for t in THINGS}
BY_COCO = {t.coco: t for t in THINGS if t.coco}


def spoken_names():
    """(spoken phrase, object name), longest phrase first, so 'water bottle' is tried before 'water'."""
    pairs = [(s, t.name) for t in THINGS for s in t.spoken]
    return sorted(pairs, key=lambda p: -len(p[0]))
