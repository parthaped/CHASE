"""The capstan dog's tasks for Isaac Lab 3 on the Newton (MJWarp) backend.

Linked into Isaac Lab as isaaclab_tasks/contrib/capstan by amarel/config.sh, beside the MEVIUS2 / CHASE package
(isaaclab_tasks/contrib/mevius2), whose task configs these reuse:   uv run isaaclab list_envs --keyword Capstan

  Capstan-Flat, -Stride, -Hop, -Act        an ideal drive, the body's velocity given to the policy
  Capstan-Trot-Real, -Trot-Real-F, -Trot-Real-FH, -Trot-Real-E1 to E6 (paid by the watt; E6 on stronger knee springs, a what-if), -Walk-Real, -Walk-Real-F, -Walk-Real-FH, -Walk-Real-H, -Hop-Real, -Hop-Real-Stay(-More), -Hop-Real-Still(-More), -Act-Real, -Terrain-Real(-H) (rough ground, slopes, stairs; the policy blind)
                                           the real robot's world (capstan_env_cfg._real): a drive with latency,
                                           friction, rope slack and stretch, motors off their nominal, no velocity sensor
"""
import gymnasium as gym

_IDEAL, _REAL = "CapstanFlatPPORunnerCfg", "CapstanRealPPORunnerCfg"
for _id, _cfg, _agent in (
        ("Capstan-Flat", "capstan_env_cfg:CapstanFlatEnvCfg", _IDEAL), ("Capstan-Stride", "capstan_env_cfg:CapstanStrideEnvCfg", _IDEAL),
        ("Capstan-Hop", "capstan_env_cfg:CapstanHopEnvCfg", _IDEAL), ("Capstan-Act", "capstan_env_cfg:CapstanActEnvCfg", _IDEAL),
        ("Capstan-Trot-Real", "capstan_env_cfg:CapstanTrotRealEnvCfg", _REAL), ("Capstan-Walk-Real", "capstan_env_cfg:CapstanWalkRealEnvCfg", _REAL),
        ("Capstan-Walk-Real-H", "capstan_env_cfg:CapstanWalkRealHEnvCfg", _REAL), ("Capstan-Hop-Real", "capstan_env_cfg:CapstanHopRealEnvCfg", _REAL),
        ("Capstan-Act-Real", "capstan_env_cfg:CapstanActRealEnvCfg", _REAL),
        ("Capstan-Trot-Real-F", "capstan_env_cfg:CapstanTrotRealFEnvCfg", _REAL), ("Capstan-Trot-Real-FH", "capstan_env_cfg:CapstanTrotRealFHEnvCfg", _REAL),
        ("Capstan-Walk-Real-F", "capstan_env_cfg:CapstanWalkRealFEnvCfg", _REAL), ("Capstan-Walk-Real-FH", "capstan_env_cfg:CapstanWalkRealFHEnvCfg", _REAL),
        ("Capstan-Act-Real-Calm", "capstan_env_cfg:CapstanActRealCalmEnvCfg", _REAL), ("Capstan-Act-Real-Nudge", "capstan_env_cfg:CapstanActRealNudgeEnvCfg", _REAL),
        ("Capstan-Hop-Real-Stay", "capstan_env_cfg:CapstanHopStayRealEnvCfg", _REAL), ("Capstan-Hop-Real-Stay-More", "capstan_env_cfg:CapstanHopStayMoreRealEnvCfg", _REAL),
        ("Capstan-Hop-Real-Still", "capstan_env_cfg:CapstanHopStillRealEnvCfg", _REAL), ("Capstan-Hop-Real-Still-More", "capstan_env_cfg:CapstanHopStillMoreRealEnvCfg", _REAL), ("Capstan-Hop-Real-Narrow-More", "capstan_env_cfg:CapstanHopNarrowMoreRealEnvCfg", _REAL),
        ("Capstan-Trot-Real-E1", "capstan_env_cfg:CapstanTrotRealE1EnvCfg", _REAL), ("Capstan-Trot-Real-E2", "capstan_env_cfg:CapstanTrotRealE2EnvCfg", _REAL),
        ("Capstan-Trot-Real-E3", "capstan_env_cfg:CapstanTrotRealE3EnvCfg", _REAL), ("Capstan-Trot-Real-E4", "capstan_env_cfg:CapstanTrotRealE4EnvCfg", _REAL),
        ("Capstan-Trot-Real-Tall", "capstan_env_cfg:CapstanTrotRealTallEnvCfg", _REAL), ("Capstan-Trot-Real-E7", "capstan_env_cfg:CapstanTrotRealE7EnvCfg", _REAL), ("Capstan-Trot-Real-E5", "capstan_env_cfg:CapstanTrotRealE5EnvCfg", _REAL), ("Capstan-Trot-Real-E6", "capstan_env_cfg:CapstanTrotRealE6EnvCfg", _REAL),
        ("Capstan-Terrain-Real", "capstan_env_cfg:CapstanTerrainRealEnvCfg", _REAL), ("Capstan-Terrain-Real-H", "capstan_env_cfg:CapstanTerrainRealHEnvCfg", _REAL),
        ("Capstan-Terrain-Real-H2", "capstan_env_cfg:CapstanTerrainRealH2EnvCfg", _REAL), ("Capstan-Terrain-Real-H3", "capstan_env_cfg:CapstanTerrainRealH3EnvCfg", _REAL),
        ("Capstan-Terrain-Real-Scan", "capstan_env_cfg:CapstanTerrainRealScanEnvCfg", _REAL),
        ("Capstan-Trot-Real-G", "capstan_env_cfg:CapstanTrotRealGEnvCfg", _REAL), ("Capstan-Terrain-Real-G", "capstan_env_cfg:CapstanTerrainRealGEnvCfg", _REAL),
        ("Capstan-Trot-Real-G2", "capstan_env_cfg:CapstanTrotRealG2EnvCfg", _REAL), ("Capstan-Trot-Real-G3", "capstan_env_cfg:CapstanTrotRealG3EnvCfg", _REAL),
        ("Capstan-Run-Real", "capstan_env_cfg:CapstanRunRealEnvCfg", _REAL), ("Capstan-Run-Real-Fast", "capstan_env_cfg:CapstanRunRealFastEnvCfg", _REAL)):
    for _suffix, _play in (("-v0", ""), ("-Play-v0", "_PLAY")):
        gym.register(
            id=_id + _suffix,
            entry_point="isaaclab.envs:ManagerBasedRLEnv",
            disable_env_checker=True,
            kwargs={
                "env_cfg_entry_point": f"{__name__}.{_cfg}{_play}",
                "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:{_agent}",
            },
        )
gym.register(id="Capstan-Box-Flat-v0", entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True,       # a smoke-test fallback, not the robot
             kwargs={"env_cfg_entry_point": f"{__name__}.capstan_box_cfg:CapstanBoxFlatEnvCfg",
                     "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:{_IDEAL}"})
