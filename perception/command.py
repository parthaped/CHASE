"""From the words a speech-to-text model heard to a command the robot acts on: an action and, if it needs one, an object.

A fixed grammar, no language model: the robot's first commands are few and a wrong guess moves a 17 kg machine, so a
request that does not fit is refused and asked again. The language model of requirement FR-15 slots in later behind the
same function; this is what it falls back on with no network and what its answers are checked against.

    from command import parse
    parse("Hey Chase, could you bring me the water bottle please?")
        -> Command(action='fetch', thing='bottle', skills=('find', 'go_to', 'pick', 'go_to', 'hand_over'), ...)
    parse("stop")          -> Command(action='stop', thing=None, ...)
    parse("bring me the")  -> Command(action=None, ..., why='an action that needs an object, and no object I know')

Actions and the skills of FR-15 each one stands for:
    fetch    find, go_to, pick, go_to, hand_over     "bring me the X", "fetch the X", "get my X", "grab the X", "hand me the X"
    find     find                                    "find the X", "where is my X", "look for the X"
    come     go_to (the speaker)                     "come here", "come to me"
    stop     (stops everything; not a skill)         "stop", "halt", "freeze", "wait", "don't move", "that's enough", "whoa"
    release  hand_over (the release)                 "let go", "drop it", "release", "got it"

"stop" wins over everything else in the sentence, and is matched even when the rest is noise.

    python perception/command.py "bring me my keys"      prints the command as JSON
    python perception/command.py --self-test             runs the built-in examples
"""
import difflib
import json
import re
import sys
from dataclasses import asdict, dataclass

from objects import BY_NAME, spoken_names

SKILLS = {"fetch": ("find", "go_to", "pick", "go_to", "hand_over"), "find": ("find",), "come": ("go_to",), "stop": (), "release": ("hand_over",)}
NEEDS_THING = ("fetch", "find")
# What people say for each action, as whole words. Order matters only inside an action; between actions see parse().
PHRASES = {
    "stop": ("stop", "halt", "freeze", "wait", "hold it", "hold on", "stay", "cancel", "never mind", "nevermind",
             "don't move", "dont move", "do not move", "that's enough", "thats enough", "that is enough", "whoa", "woah", "stand still"),
    "release": ("let go", "let it go", "drop it", "release", "got it", "i got it", "i have it", "put it down"),
    "come": ("come here", "come to me", "come over here", "come over", "come back", "over here"),
    "find": ("where is", "where's", "where are", "wheres", "find", "look for", "search for", "locate", "do you see", "can you see"),
    "fetch": ("bring", "fetch", "get", "grab", "hand me", "hand over", "give me", "pass me", "pick up", "i need", "i want", "can i have", "could i have"),
}
# What speech-to-text models write for these words often enough to be worth undoing before matching.
HEARD_AS = (("millimetres", "millimeter"), ("millimeters", "millimeter"), ("millimetre", "millimeter"), ("ten mm", "ten millimeter"),
            ("10 millimeter", "ten millimeter"), ("10 mm", "ten millimeter"), ("10mm", "ten millimeter"), ("t v", "tv"), ("t.v.", "tv"),
            ("tee vee", "tv"), ("fetched", "fetch"), ("brings", "bring"), ("what are bottle", "water bottle"), ("re mote", "remote"))
NAME = ("hey chase", "hi chase", "ok chase", "okay chase", "chase")       # the robot's name, dropped before matching


@dataclass(frozen=True)
class Command:
    action: str | None        # fetch, find, come, stop, release, or None if the request is not understood
    thing: str | None         # an object's name from objects.py, or None
    skills: tuple             # the FR-15 skills the action stands for, in order
    heard: str                # the words as they were given
    cleaned: str              # the words as they were matched
    why: str                  # empty if understood; otherwise what was missing, for the robot to say back

    @property
    def ok(self):
        return self.action is not None


def clean(text):
    """Lower case, no punctuation, the robot's name and the usual mishearings taken out."""
    t = text.lower().replace("’", "'")
    t = re.sub(r"[^a-z0-9' ]+", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    for wrong, right in HEARD_AS:
        t = re.sub(rf"\b{re.escape(wrong)}\b", right, t)
    for n in NAME:
        if t.startswith(n + " ") or t == n:
            t = t[len(n):].strip()
            break
    return t


def _has(text, phrase):
    return re.search(rf"\b{re.escape(phrase)}\b", text) is not None


def _thing(text):
    """The object named in the text. Exact words first; then one word nearly right (a model writing 'bottel' or 'wench')."""
    for phrase, name in spoken_names():
        if _has(text, phrase):
            return name
    words = text.split()
    singles = {p: n for p, n in spoken_names() if " " not in p and len(p) >= 5}
    for w in words:
        if len(w) < 5:
            continue
        near = difflib.get_close_matches(w, singles, n=1, cutoff=0.84)
        if near:
            return singles[near[0]]
    return None


def parse(text):
    """The command in what was heard. Never raises: a request it cannot read comes back with action None and the reason."""
    t = clean(text or "")
    if not t:
        return Command(None, None, (), text or "", t, "nothing was heard")
    if any(_has(t, p) for p in PHRASES["stop"]):
        return Command("stop", None, SKILLS["stop"], text, t, "")
    thing = _thing(t)
    for action in ("release", "come", "find", "fetch"):
        if not any(_has(t, p) for p in PHRASES[action]):
            continue
        if action == "come" and thing is not None:
            continue                                        # "come here and get the bottle": the object decides
        if action in NEEDS_THING and thing is None:
            return Command(None, None, (), text, t, "an action that needs an object, and no object I know")
        return Command(action, thing if action in NEEDS_THING else None, SKILLS[action], text, t, "")
    if thing is not None:                                   # "the remote, please": an object alone is a request for it
        return Command("fetch", thing, SKILLS["fetch"], text, t, "")
    return Command(None, None, (), text, t, "no action I know")


EXAMPLES = (
    ("Bring me the water bottle.", "fetch", "bottle"), ("Hey Chase, could you fetch my keys, please?", "fetch", "keys"),
    ("Get my phone", "fetch", "phone"), ("Grab the TV remote.", "fetch", "remote"), ("hand me the ten millimeter wrench", "fetch", "wrench"),
    ("I need the 10mm wrench", "fetch", "wrench"), ("Can I have my medicine?", "fetch", "bottle"), ("Find the remote control", "find", "remote"),
    ("Where's my phone?", "find", "phone"), ("Where are my keys", "find", "keys"), ("Look for the cup.", "find", "cup"),
    ("Come here.", "come", None), ("Chase, come to me", "come", None), ("Stop!", "stop", None), ("Chase stop", "stop", None),
    ("no no wait", "stop", None), ("Don't move.", "stop", None), ("That’s enough.", "stop", None), ("Whoa!", "stop", None),
    ("Stand still.", "stop", None), ("Stop, don't bring the bottle", "stop", None), ("Let go.", "release", None), ("Got it", "release", None),
    ("drop it", "release", None), ("let go of the bottle", "release", None), ("the remote please", "fetch", "remote"), ("Bring me the water bottel", "fetch", "bottle"),
    ("come here and get the bottle", "fetch", "bottle"), ("Bring me the", None, None), ("What time is it?", None, None), ("", None, None),
    ("fetch the umbrella", None, None),
)


def self_test():
    bad = 0
    for text, action, thing in EXAMPLES:
        c = parse(text)
        good = (c.action, c.thing) == (action, thing)
        bad += not good
        print(f"{'ok ' if good else 'BAD'} {text!r:48s} -> {c.action}, {c.thing}{'   (' + c.why + ')' if c.why else ''}")
    print(f"{len(EXAMPLES) - bad} of {len(EXAMPLES)} as expected")
    return bad


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    if "--self-test" in sys.argv:
        return 1 if self_test() else 0
    c = parse(" ".join(sys.argv[1:]))
    print(json.dumps({**asdict(c), "ok": c.ok, "prompts": BY_NAME[c.thing].prompts if c.thing else None}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
