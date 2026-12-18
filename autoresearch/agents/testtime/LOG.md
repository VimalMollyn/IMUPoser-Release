# Every number looked at, in the order looked at

Times are fig3 clock (UTC; ET = UTC - 5). Each step names the log (copied to `logs/`) that holds every number of that step; the
key numbers are repeated here. Nothing on the report sets (TotalCapture, DIP-IMU test) was looked at between step 1 and the final
run except the reproduction (step 2), which only re-scores the existing checkpoints exactly as their `final.json` did.

1. **Before the protocol** (16 Dec ~20:30 ET): `meta.json` and `final.json` of the thirteen checkpoints (call conventions and their
   own scores; the scores are the ones the brief quotes). `ckpt_six/*/final.json`.
2. **01:40-01:53 `01_repro.log`**: the thirteen checkpoints re-scored by `tt.py` on both report sets (TotalCapture all thirteen with
   the amass vector; DIP-IMU test the six unadapted with amass, the seven joint-trained with dip). Largest difference to
   `final.json` 0.0002 deg in SIP and angular error, 0.000 cm in position and mesh: reproduced.
3. **01:53 `02_sanity.log`**: Newton polar projection vs SVD 1.4e-6; quick SIP / angular vs the evaluator 11.6550 / 11.6550 and
   6.0966 / 6.0965 (DIP-IMU test, one checkpoint: the only report-set number in the step, identical to step 2); mirroring on the
   synthetic validation set: labels mirrored twice exact, mirrored synthetic sensors match the mirrored pose's bones (0.079 deg,
   same as unmirrored); one unadapted model plain SIP 5.771 / angular 4.225, mirrored input mirrored back 7.569 / 5.904.
4. **01:58-02:16 `03_sel_post.log`**: ensembles, smoothing, sensor orientations into the output, error per joint, on `xs` and `dipT`.
5. **02:17-02:18 `10_sel_kin.log`**: knee / elbow hinge diagnostics and projection on `xs` and `dipT`.
6. **02:19-02:20 `11_sel_rebase.log`**: rebase on `xs` and `dipT` (rows for `xs` read before amendment 4 was written, `dipT` rows after).
7. **02:21-02:31 `04_sel_tta.log`**: mirroring and heading TTA on `xs` and `dipT`.
8. **02:25-02:27 `12_pairs.log`**: two-member ensembles by kind on `xs`.
9. **02:37-02:44 `05_sel_win.log`**: windowing on `xs` and `dipT`, single-window error by position.
10. **02:44-03:07 `06_sel_cal_valp.log`, `07_sel_cal_dipT.log`, `09_sel_cal_xs.log`**: label-free calibration on the selection sets
    (synthetic recovery test, DIP-IMU train as recorded and with injected twists, held-out Xsens as recorded).
11. **03:07 / 03:09-03:10 `13_sel_robust.log`**: first attempt crashed (a variant named twice was cached twice over; three cache
    files of doubled length removed, `ensure` fixed); rerun: amendment-4 check on DIP-IMU train with injected twists.
12. **03:11 `DECISIONS.md` and `final_config.json` written and copied to fig3; then the one report-set run started.**
13. **03:11-03:46 `15_final.log`**: the report-set run (every row of the findings table), read as it was printed.
14. **03:13-03:14 `14_shift.log`** (CPU, while step 13 ran; selection sets only): raw SIP vs SIP with each wearer's own constants
    removed, for the ensemble and the knee / rebase levers.
15. **03:46 `18_diag_sensors.log`** (post hoc, uses labels of every set including the report sets, chooses nothing): measured sensor
    orientation vs label bone per sensor, constant part per subject, and the ensemble's own error on that bone.
16. **03:46- `16_oracle_tc.log`, `17_oracle_dip.log`**: label-based mounting rotations through the frozen model (cross-fitted on the
    subject's other sequences, and the ceiling fitted on the scored sequences), the reference for lever 5.
17. **04:00-04:42**: label-based reference read as printed (`16_oracle_tc.log`, `17_oracle_dip.log`); all results and logs copied
    here. Prediction cache left on fig3 (`$B/agents/testtime/cache`, 20 GB; regenerable, safe to delete).
