"""What the leg build guide says, set against open documentation: (claim, result, source) rows for section 8,
and the changes the check led to. Only pages that were actually opened on 2026-12-05 are cited. Sources are
paraphrased, not quoted."""


def a(url, text=None):
    return f'<a class="url" href="{url}">{text or url}</a>'


OK, PART, NONE = "Confirmed", "Partly", "No open source found"

CROSS = [
    # ---------------- motor
    ("Tooth order for 12 teeth and 14 magnets is A a b B C c a A B b c C; neighbouring teeth of a phase are wound opposite ways.", OK,
     a("https://en.wikipedia.org/wiki/Outrunner", "Wikipedia, Outrunner") + "; " + a("https://aotenjo.xyz/docs/winder/winding-config/", "aotenjo winder docs")),
    ("Phases can all be wound with the same moves if they start on teeth 1, 5 and 9.", OK,
     a("https://www.desfordflyers.co.uk/Rewind.html", "Desford Flyers rewind page") + " (its joins fall at those teeth)"),
    ("\"Clockwise as seen from the tooth's tip\", and how to carry the wire from tooth 2 to tooth 7.", NONE,
     "No guide defines a viewpoint or the jumper's route. Only one tooth's direction against another's matters, so this guide fixes its own."),
    ("Star in place of delta divides KV by 1.73; KV falls as turns rise. 335 x 22/40 / 1.73 = 106.", OK,
     a("http://fishpepper.de/2017/11/10/tutorial-brushless-motor-rewinding-based-on-a-br1103b/", "fishpepper rewinding tutorial") + "; " + a("https://rftools.io/blog/bldc-winding-turns-wire-gauge-patterns/", "rftools")),
    ("Torque for each amp = 8.27 / KV, and the amp is the peak of the phase current.", OK,
     a("https://docs.odriverobotics.com/v/0.5.6/getting-started.html", "ODrive 0.5.6, getting started") + "; " + a("https://discourse.odriverobotics.com/t/where-does-the-formula-for-calculating-torque-come-from/1169", "ODrive forum, where the 8.27 comes from")),
    ("24 AWG is 0.511 mm, 0.205 mm², 84 milliohm a metre.", OK, a("https://en.wikipedia.org/wiki/American_wire_gauge", "Wikipedia, American wire gauge")),
    ("14 magnets is 7 pole pairs.", OK, a("https://docs.odriverobotics.com/v/0.5.6/getting-started.html", "ODrive 0.5.6, getting started")),
    ("One unbroken wire a phase; repair the stator's coating first; no reading from any phase to the steel; lead-to-lead resistances alike; scrape the enamel before soldering; flexible leads; lock the coils.", OK,
     a("https://www.desfordflyers.co.uk/Rewind.html", "Desford Flyers") + "; " + a("http://fishpepper.de/2017/11/10/tutorial-brushless-motor-rewinding-based-on-a-br1103b/", "fishpepper") + "; "
     + a("https://trybotics.com/project/Rewinding-a-Brushless-Motor-53061", "Rewinding a Brushless Motor") + "; " + a("https://blog.uavmodel.com/fpv-motor-winding-diagnosis-detecting-burnt-phases-shorts-and-resistance-imbalance-2026-guide/", "UAVMODEL winding diagnosis")),
    ("Measure KV by spinning the motor and reading AC volts between two leads: KV = rpm / (1.414 x volts).", PART,
     a("https://tytorobotics.com/blogs/articles/how-to-calculate-motor-poles-and-brushless-motor-kv", "Tyto Robotics") + " and others add an empirical 0.95. The driver's 8.27 has no such factor, so this guide leaves it out."),
    ("The driver's default calibration settings suit this motor.", "Wrong: changed",
     a("https://raw.githubusercontent.com/odriverobotics/ODrive/fw-v0.5.6/Firmware/MotorControl/motor.hpp", "ODrive firmware, motor.hpp") + ": defaults are 10 A and 2 V, which about 0.5 ohm cannot meet. See section 6."),
    ("About 5 A can be held all day (0.45 N·m).", "Not supported",
     a("https://rftools.io/blog/bldc-winding-turns-wire-gauge-patterns/", "rftools") + " gives 3 to 5 A/mm² with no airflow, 5 to 8 with airflow, 8 to 12 forced. 5 A in this wire is about 17 A/mm² RMS. Now stated as a figure to prove by test."),
    # ---------------- rope
    ("The ratio is taken to the middle of the rope, not to the bare drum.", OK,
     a("https://www.aaedmusa.com/projects/cara", "Aaed Musa, CARA") + ": his first drives came out 7.9 and 8.2 to 1 for this reason. He advises measuring the real ratio."),
    ("The rope crosses between the drums (figure of eight) and lies in a screw-thread groove on the motor drum.", OK,
     a("https://github.com/aaedmusa/Capstan-Drive", "Aaed Musa, Capstan-Drive") + "; " + a("https://arxiv.org/html/2507.15693", "Forte arm paper")),
    ("The sector's rim needs a shallow thread too, advancing (ratio x drum pitch) a turn.", OK,
     a("https://cctomm.ca/2023/CCToMM_M3_Symposium_paper_2.pdf", "CCToMM 2023 capstan paper") + ", which also gives its hand: opposite to the motor drum's."),
    ("Rope held on the motor drum by friction alone, about five turns.", PART,
     "Common in open designs: " + a("https://web.stanford.edu/group/hapkit/files/HapkitAssemblyInstructions_v11_11_15.pdf", "Stanford Hapkit") + " uses 3 turns, "
     + a("https://www.aaedmusa.com/projects/capstandrive", "Aaed Musa") + " says 3 to 5 turns are enough. Other designs lock the cable to the drum, and one paper notes a friction-only drum can slip."),
    ("Friction of 0.08 between rope and drum.", PART,
     a("https://www.samsonrope.com/docs/default-source/technical-bulletins/tb_coeffecient_of_friction.pdf", "Samson friction bulletin") + ": bare Dyneema on steel is 0.04 to 0.10. "
     "But this rope's surface is polyester (about 0.2 on metal, " + a("https://practical-sailor.com/?p=818467", "Practical Sailor") + "). Nobody publishes either on printed plastic."),
    ("Standing tension must be at least half the peak rope force; work the joint and re-tension.", OK,
     a("https://patents.google.com/patent/US20070149328", "US 2007/0149328") + "; " + a("https://psdl.engin.umich.edu/pdf/PreEng-Awtar-CableTension.pdf", "Awtar et al., cable tension")),
    ("Mastrant-M 1 mm: 1.3 mm across, 100 kg break, 30 kg working load, Dyneema DM20.", "Confirmed, with a correction",
     a("https://www.mastrant.com/our-story/ropes-details", "Mastrant rope table") + ": the DM20 is the core; the cover is braided polyester."),
    ("DM20 is the grade that does not creep.", OK,
     a("https://www.dyneema.com/design-with-dyneema/dyneema-product-portfolio", "Dyneema product list") + ". The maker's claim is for under 40 °C and under 20 % of break."),
    ("New rope beds in and should be pre-stretched and re-tensioned.", OK,
     a("https://samsonrope.com/resources/recreational-marine/elongation-and-creep", "Samson, elongation and creep") + "; " + a("https://www.aaedmusa.com/projects/cara2", "Aaed Musa, CARA 2.0") + " (he now pre-stretches)."),
    ("A knot costs this kind of rope a large share of its strength.", OK,
     a("https://www.yacht.de/en/equipment/cordage/tear-test-this-is-how-much-knots-in-ropes-reduce-the-breaking-load/", "YACHT knot test") + " on covered Dyneema: double figure-of-eight loses 47 %, bowline 53 %, fisherman's 70 %. "
     + a("https://www.ussailing.org/wp-content/uploads/2018/01/Dyneema-Spectra-Lifeline-Revision-Jan-2014.pdf", "US Sailing") + ": knots hold 40 to 50 %."),
    ("A 9.1 mm drum is large enough for a 1.3 mm rope (7 to 1).", PART,
     a("https://www.elishawebb.com/Samson%20Rope/RopeUsersManual.pdf", "Samson rope user's manual") + ": at least 8 to 1 for a running sheave, 3 to 1 for a fixed surface. Ours is just under the first."),
    ("3.5 times the rope's strength over the tight side's load is enough.", PART,
     "It is inside Mastrant's own working load (3.3 to 1) but under the 5 to 1 that the Samson manual calls the usual minimum."),
    ("Groove shape, pitch and the drum's material.", PART,
     "Round groove at least 10 % wider than the rope (Samson): ours is. Pitch about 1.5 rope thicknesses (" + a("https://arxiv.org/html/2507.15693", "Forte") + "): ours is 1.9 mm, 1.46 thicknesses. "
     "Aaed Musa printed CARA's small drums solid in carbon-filled PET because they are the highest-stressed part. Print direction, groove depth and creep of a printed drum: nothing published."),
    ("What goes wrong with printed rope drives.", "Reported failures",
     a("https://wilsonfabrication.com/open-source-robot-dog/", "Wilson Fabrication") + ": the turns fed off the end of the drum and tension was lost; a printed drum slipped on its shaft. "
     + a("https://www.chiefdelphi.com/t/dyneema-capstan-drive-issue/518867", "Chief Delphi") + ": rope walks and jams on a drum with no groove."),
]

CHANGED = [
    "<b>Winding order.</b> All three phases are now wound with the same four moves, starting on teeth 1, 9 and 5. The first draft started phase B on tooth 3 with its own directions, which is correct but easier to get wrong.",
    "<b>Driver settings.</b> The default calibration current and voltage fail on a motor of about half an ohm a phase. Section 6 now gives settings that work, and says the driver's amps are peak, not RMS.",
    "<b>All-day current.</b> The 5 A (0.45 N·m) figure is several times the published rules of thumb for wire loading. It is now a target to prove on the first motor, before the other eleven are wound.",
    "<b>The rope's surface is polyester</b>, not bare Dyneema. Polyester grips two to three times better, so friction on the motor drum is likely better than the 0.08 assumed. It also seals cleanly with a lighter.",
    "<b>Hand of the rim's thread.</b> It is the opposite hand to the motor drum's, like two meshing helical gears. The first draft said the same hand.",
    "<b>Knot.</b> Bowlines, fisherman's knots and half hitches slip or cut the strength too far in this rope. The first issue used a double figure-of-eight behind three friction turns; with the tensioner as now drawn it is one turn round the clamp screw under a washer, then a figure-of-eight stopper knot, with the tail glued.",
    "<b>Added:</b> a trial tooth before winding, a test to the steel after each phase, a check of the star point, measuring the real ratio after assembly, rope checks tied to the drum's small bend radius, and a note that the no-creep claim holds below 40 °C.",
]
