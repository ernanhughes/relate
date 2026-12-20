# Benchmarks (capability-organized, not wave-organized)

- `bridges/`: Procrustes/Ridge/linear, preservation profiles, usable_for.
- `calibration/`: distributions, FAR/FRR, ambiguity regions, stale thresholds.
- `compression/`: retention vs faithfulness (geometry != verification).
- `cross-space/`: native space comparison, calibration transfer.
- `geometry/`: shape diagnostics and invariants (no semantic verdict).
- `hard-negatives/`: hard-negative ordering, raw geometry vs relation readout.
- `neighborhoods/`: recovery vs neighborhood fidelity.
- `operators/`: identity / constant-delta / linear / affine operators, `NONE_PASS`.
- `preservation/`: scoped usability policies and verdicts.
- `semantic-ids/`: **fixture-only** deterministic verification/demo for the closed RELATE-SID programme; not real-embedding or qualification evidence (see `RELATE-SID-FINAL.md`).
- `signal-bundles/`: evidence composition and external-signal separation.

Each benchmark ships a manifest (corpus release hash + space hashes + code
version) so a result is reproducible without reopening history.
