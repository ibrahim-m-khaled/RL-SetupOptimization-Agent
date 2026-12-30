"""Driver-conditioned setup optimisation: Ibrahim's RL setup agent searching car setups for Jad's style drivers.

Modules:
    paths        where the pinned projects live (external/), `configure()` before importing rlsetup / style_rl
    backend      style-rl's driving backend on the AC SF70H with live setup knobs (rlsetup.ac)
    setup_agent  the A3 'rlfix_noactor' setup agent on the AC car (critic without the sf70h_f1 game-q1 input)
"""
BACKEND_NAME = 'ocdlap:ac_sf70h_knobs'
SETUP_ENV = 'STYLE_AC_SETUP'
