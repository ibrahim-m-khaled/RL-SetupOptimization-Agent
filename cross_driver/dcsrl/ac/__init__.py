"""Running Jad's frozen style drivers in the Assetto Corsa game, to validate setups found in OCD (no learning anywhere).

Design: the driver's whole evaluation pipeline runs in the OCD Monza frame, unchanged. Each AC telemetry packet is mapped into that frame
by one rigid transform (frame.Frame, fitted by align.py from the AC track borders); the same Course (line, edges, QSS speeds), settle
driver, observation (style_rl.drive.ac_obs), actor (style_rl.drive.portable, NumPy forward pass only) and body (style_rl.drive.body) then
drive the car, and the same style zone scores the lap. Only the teleport (car placement) is mapped back into AC coordinates.

    bundle.py    Mac: inside a real label job, export the driver bundle (actor, effective body, EnvConfig, Course arrays) and run the
                 contract lap (OCD states -> AC packets -> AC-side stack must give the OCD observation and command)
    runtime.py   load a bundle without OCD / SB3 / torch (the PC side)
    frame.py     AC planar frame <-> OCD frame; AC-style packets from OCD states
    runner.py    PC: the frozen evaluation laps in the game (standard + alternate starts), traces, actor fingerprint checks
    score.py     style report and jad-v2-accept label of game laps
    fake_ac.py   tests: an AC Gym look-alike server backed by OCD physics, for an end-to-end run of runner.py on the Mac
    setups.py    AC setup .ini files of OCD setups (setup.ini bounds enforced)
    align.py     AC track borders -> Frame + report (how well AC Monza matches OCD Monza)
"""
