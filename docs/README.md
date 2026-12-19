# CHASE Capstone Documents

Planning documents for CHASE, a legged robot dog with an arm and a personal memory. Rutgers ECE Senior Capstone Design, 14:332:449 (Fall 2026) and 14:332:448 (Spring 2027). Team SP27-26: Partha Pediredla (point of contact), Shiv Patel, Ved Patel, Tirth Patel; advisor Prof. Zhao Zhang. Vision board, with the robot as drawn and the simulated fetch run: https://parthaped.github.io/CHASE/

CHASE is the project name since 2026-11-29. The letters are the five subsystems the robot is built from: Capstan actuation (the rope-drive leg joints the team builds), Human identification (face and voice), Articulated manipulation (the arm), Semantic memory (what it retains about each person) and Edge inference (speech, vision and language models on the computer it carries). CHASE replaced the working name V-AID. The repository and the site address were renamed to CHASE in December 2026; the name survives in the code identifiers (`vaid_*`, `VAID_*`), left unchanged so that paths and trained policies keep working. Since 2026-12-04 the robot is the capstan-drive dog of the repository's [README](../README.md); the planning documents below carry a dated note where their mechanical sections are superseded.

| File | What it is | Feeds which deliverable |
|---|---|---|
| [proposal.md](proposal.md) | One-document pitch: problem, what we build, how it differs, system, milestones, budget, risks | Conceptual design report abstract and body; Round I slides |
| [block-diagrams.md](block-diagrams.md) | Seven preliminary block diagrams and flowcharts (SVG in `diagrams/`, Mermaid sources, generator script) | Report preliminary design figures; Round I slide 4 |
| [requirements.md](requirements.md) | Numbered requirements (functional, performance, interface, safety), constraints, architecture, phases, cost, schedule | Conceptual design report sections I to IV; test plan for the final report |
| [statement-of-work.md](statement-of-work.md) | SOW in the handbook's format: background, solution, scope, deliverables, work plan and task allocation, budget, standards | "Project SOW Submission" on Canvas (20 percent of the 449 grade) |
| [compute-host-selection.md](compute-host-selection.md) | Raspberry Pi 5 vs Jetson Orin Nano Super vs M1 Mac mini for the agentic stack; decision matrix; memory budget | Report preliminary design; Q&A backup slide |
| [memory-and-user-recognition.md](memory-and-user-recognition.md) | Face + voice identity fusion, enrollment, permission tiers, RAG memory schema, write and read paths, privacy, tests | Report preliminary design and test plan |
| [assignments/project-cost/](assignments/project-cost/project-cost.html) | Cost assessment, itemized USD 1,000 budget by funding source, the unfunded second phase, and the budget narrative (HTML source and PDF) | "Assignment on Project Cost" on Canvas; report cost section |
| [assignments/sow/](assignments/sow/) | The statement of work on the department's LaTeX template (source and PDF) | "Project SOW Submission" on Canvas |
| [round1-presentation-outline.md](round1-presentation-outline.md) | Slide-by-slide content for the six-slide Round I template with timing | Round I presentation |
| [references.md](references.md) | Program documents, past projects, hardware and software sources, standards | Report references section |

## Key decisions recorded here

1. On-robot computer: Jetson Orin Nano Super 8 GB (decided 2026-11-06; a Raspberry Pi 5 is too slow for speech, identity and a local language model together). Detection runs on the OAK-D to save Jetson memory. Borrow before buying. A laptop or Mac mini only as an optional home edge node.
2. Memory: no model retraining. Structured memories in SQLite plus a vector index, retrieved per speaker before each request, with subject and audience tags for multi-user privacy.
3. Identity: ArcFace faces plus ECAPA-TDNN voices, fused; guest by default; owner-only enrollment; "forget me" deletes everything.
4. Mechanics and actuators (design change 2026-12-04): the robot's own printed body with all twelve motors inside it, after the drive placement of Aaed Musa's CARA; thigh 230 mm and shank 270 mm with all four knees pointing back; twelve capstan (rope) drives the team builds (TYI 5008 rewound by hand to 90 KV, 1 mm Dyneema DM20 rope, 21:1 at hip and knee, 12:1 at abduction, one MKS XDrive Mini a joint, about USD 95 each), eight in the first phase with the abduction joints held still; the OAK-D Lite in the nose; the SO-101 servo arm on the deck. Drawing and checks in `../cad/`.
5. Safety: a separate microcontroller owns gait, arm limits, geofence and E-stop; the LLM only selects from a fixed skill menu.
6. Budget: USD 1,000 in hand (department 300, advisor 200, personal contribution 500). At December prices Phase 1 (eight leg joints, the arm, the structure and the electronics, on a tether) costs USD 1,188, so it is USD 188 over and that is open; Phase 2 (about USD 486, a seed-money request due the third week of February) adds the four abduction joints and the battery. Owned or loaned equipment is worth about USD 449. Item by item in `chase-dog/CHASE_cost_table.pdf`; the cost assignment in `assignments/project-cost/` is the earlier submission.
7. Simulation: gaits trained in Isaac Lab 3 + Newton on Rutgers Amarel through SLURM jobs only, with a non-ideal model of the rope drive (latency, friction, slack, stretch, weak motors, no body-speed sensor), and checked on an independent MuJoCo model on a laptop (`../sim/capstan/`). The trained walk passes 86 of 90 test runs with no falls.

## Program facts that shape the plan (handbook of August 2025 and the department ordering notice, read on Canvas 2026-11-29)

- Fall (449): team and advisor submission, SOW, Round I presentation (7 + 3 min), conceptual design report (IEEE format, 3 to 6 pages). Grading: 10 percent Round I, 30 percent participation, 20 percent SOW, 20 percent report, 20 percent assignments.
- Spring (448): Round II (progress), updated report, Round III (demo), pitch video under 5 min, poster 44 x 34 in PDF, final report, Project at a Glance abstract, Expo.
- Budget: USD 300 per project through the department order system (ECE Apps), approved vendors only, advisor approval, no reimbursements, no software or subscriptions; seed-money applications by the third week of February; ordering deadline about March 1; parts ordered through the department are returned at the end of spring; Arduino, Raspberry Pi and sensors available to borrow; EE 109 lab with safety training in January.

## Still to fill in

Workstream owners (four members, five workstreams), current Canvas deadlines, and the figures marked "verify" in references.md.
