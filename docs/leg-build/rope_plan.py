"""The rope of each joint, worked out from the drums as drawn (cad/capstan_dog.py): where it runs, how long each piece is,
how much to cut. Used by make_leg_guide.py.

One rope a direction pair: both ends are held on the large drum (a sector), and the middle makes WRAPS + 1 turns round the
motor drum in its helical groove. Between the drums the rope crosses over (the inner tangent), so the drums turn opposite
ways, like two wheels rolling on each other. Radii are on the rope's centre line.
"""
import math, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "cad"))
import capstan_dog as G  # noqa: E402

TAIL = 100.0            # mm of rope kept beyond each end of the rim: round the rim's end to the tensioner, the turns on its screw, the knot, a hand's hold
STRAIN = G.CS.STRAIN_PER_LOAD_FRACTION      # stretch per share of the breaking load (a used DM20 rope, Marlow's curve; approximate)


def plan(name):
    j = G.J[name]
    d = G.ROPE_D
    r_s = (G.SMALL_ROOT + d) / 2
    r_l = j["ratio"] * r_s
    c = j["centre_distance_mm"]
    margin = G.COLLAR_MARGIN if name == "collar" else G.ARC_MARGIN
    travel = G.TRAVEL[name]
    arc = travel + 2 * margin                                   # the rim as drawn
    alpha = math.degrees(math.acos((r_l + r_s) / c))            # each tangent point from the line of centres, at both drums
    span = math.sqrt(c * c - (r_l + r_s) ** 2)
    turns_held = G.WRAPS_OF[name] + 1
    wrap_deg = turns_held * 360.0 - 2 * alpha
    pitch = j["groove_pitch_mm"]
    per_turn = math.hypot(2 * math.pi * r_s, pitch)
    on_drum = wrap_deg / 360.0 * per_turn
    on_rim = math.radians(arc - 2 * alpha) * r_l                # both sides together, the same at every joint angle
    working = on_rim + 2 * span + on_drum
    turns = j["ratio"] * travel / 360.0
    spare = margin - alpha                                      # degrees of rim still under the rope on the short side at the end of travel
    pre, tight = j["preload_N"], j["tight_side_N"]
    return dict(joint=name, ropes=j["ropes"], ratio=j["ratio"], rope_centre_radius_motor_drum_mm=round(r_s, 2), rope_centre_radius_sector_mm=round(r_l, 2),
                motor_drum_groove_diameter_mm=round(G.SMALL_ROOT, 2), sector_groove_diameter_mm=j["large_drum_groove_mm"], centre_distance_mm=c,
                travel_deg=travel, rim_arc_deg=arc, rim_beyond_travel_each_end_deg=margin,
                tangent_point_from_line_of_centres_deg=round(alpha, 2), free_span_mm=round(span, 1),
                turns_on_motor_drum=round(wrap_deg / 360.0, 2), wrap_deg=round(wrap_deg, 1), groove_pitch_mm=pitch,
                motor_turns_over_travel=round(turns, 2), rope_walks_along_drum_mm=round(turns * pitch, 1),
                groove_turns_to_cut_on_motor_drum=round(turns + turns_held, 2), groove_length_on_motor_drum_mm=round((turns + turns_held) * pitch, 1),
                sector_helix_lead_mm_per_turn=round(pitch * j["ratio"], 1), rope_walks_across_rim_mm=round(turns * pitch, 1),
                rim_width_used_mm=round((turns + turns_held) * pitch, 1),
                on_rim_mm=round(on_rim, 1), on_rim_each_side_mid_travel_mm=round(on_rim / 2, 1), spans_mm=round(2 * span, 1), on_motor_drum_mm=round(on_drum, 1),
                working_length_mm=round(working, 1), tail_each_end_mm=TAIL, cut_length_mm=int(math.ceil((working + 2 * TAIL) / 10.0) * 10),
                rim_left_under_rope_at_end_of_travel_deg=round(spare, 2), rim_left_under_rope_at_end_of_travel_mm=round(math.radians(spare) * r_l, 1),
                rope_stays_on_rim_over_travel_deg=round(travel + 2 * min(spare, 0.0), 1) if spare < 0 else travel,
                rope_force_at_motor_peak_N=j["rope_force_at_peak_N"] / j["ropes"], preload_N=pre, tight_side_N=tight, strength_over_load=j["strength_over_load"],
                stretch_at_preload_mm=round(working * STRAIN * pre / G.ROPE["breaks_N"], 1),
                rope_gives_at_peak_deg=round(math.degrees(span * STRAIN * (j["rope_force_at_peak_N"] / j["ropes"]) / G.ROPE["breaks_N"] / r_l), 3))


PLANS = {n: plan(n) for n in ("hip", "knee", "collar")}

if __name__ == "__main__":
    import json
    json.dump(PLANS, sys.stdout, indent=1)
    leg = sum(p["cut_length_mm"] * p["ropes"] for p in PLANS.values())
    print("\none leg:", leg, "mm of rope; four legs:", 4 * leg / 1000.0, "m")
