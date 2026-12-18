# Decisions taken on the selection sets (written as they were taken, before the report-set run)

Rule (PROTOCOL.md): lowest SIP on `xs`; adopted only if at least 0.03 deg better than the default on `xs` and not worse on `dipT`
(unadapted models) in SIP and angular error; levers 6, 7, 9 also not worse on `dipT` with injected twists (amendment 4).
Applied strictly: "not worse" = difference <= 0.000 for the original rule; the 0.03 tolerance exists only for calibration (amendment 3).

| lever | evidence (selection sets) | decision tc6 (TotalCapture) | decision dip7 (DIP-IMU test) |
|---|---|---|---|
| 1 ensemble | xs: 6 members 12.941 -> 12.546, 7 members 12.463 -> 12.070 (mean single -> all) | all six | all seven |
| 2 TTA | xs, one model per family: mirror x heading-4 -0.133 / -0.142, heading-4 -0.098 / -0.141; mirror alone +1.3; dipT (s6_d384x6_BER_180k_s2): mirror x heading-4 +0.011 SIP, heading-4 +0.034 | none (best xs candidate fails the dipT condition by +0.011) | none (same dipT condition) |
| 3 windows | xs (3 models): u10 -0.018 to -0.022, u2 -0.023 (one model), Hann +0.06 to +0.09, centre-only +0.17 to +0.23, matrix mean +0.00; single windows by position: edges 13.4, centre 13.08, overlap average 12.78 | u30 (default; best candidate u10 < 0.03) | u30 |
| 4 smoothing | xs best sigma 3: singles -0.014 / -0.019, ensemble -0.008 / -0.012 | none (< 0.03) | none |
| 5 calibration (label-free, self-consistency) | valp (synthetic, known 10-deg twists): recovery slope 0.96 after 3 rounds, SIP -0.08; dipT as recorded: every candidate worse (SIP +0.11 to +0.31, ang +0.86 to +1.66; spurious 5-10 deg estimates growing with rounds); dipT with injected twists: every candidate worse than uncalibrated (+0.014 to +0.17); xs as recorded: +0.06 to +0.10 SIP, +0.41 to +0.67 ang | none (no candidate eligible) | none |
| 6 sensor orientations into output (angular error) | xs rep -2.48 (singles tc6) / -0.38 (dip7); dipT tc6 rep -3.38; amendment 4 (dipT injected, ensembles): tc6 ang 12.302 -> 11.843, dip7 5.580 -> 6.272 | rep | none (fails amendment 4) |
| 7 knee / elbow projection | xs tc6 knee 0.5 -0.206 (ang -0.034), dipT tc6 knee 0.5 -0.298 (ang -0.05); dip7 xs knee 0.5 +0.12; amendment 4: tc6 knee 0.5 23.766 -> 23.606 | knee 0.5 | none |
| 9 rebase | xs tc6 legs 0.5 -0.52 but dipT tc6 legs 0.5 +0.34; arms worse on xs; dip7 best -0.014 | none | none |

"Alone" rows on the report sets use the best selection candidate of each lever even where it is not adopted (TTA: mirror x
heading-4; windows: uniform stride 10; smoothing: sigma 3; calibration: twist, one round, each member its own estimator (the
tie-break of amendment 3 among candidates within 0.03 of the best dipT-injected score); sensor orientations: replace; knee 0.5;
rebase: not measured on the report sets), so its effect is known. The combination uses adopted levers only:
- TotalCapture: ensemble of the six unadapted checkpoints + knee projection 0.5 + measured sensor orientations written into the
  output (uniform stride 30, no TTA, no smoothing, no calibration).
- DIP-IMU test: ensemble of the seven joint-trained checkpoints (nothing else adopted).
Written 16 Dec 22:12 ET, before the report-set run (`final_config.json`).
