# RELATE-SID-02 experiment scripts

These scripts implement the real-data qualification of RELATE-SID-01. They are
research harnesses, not production Worker or RELATE runtime dependencies.

## Reproduce

From `C:\Projects\relate`:

```powershell
python benchmarks\semantic-ids\sid02\prepare_cohorts.py
$env:HF_HUB_OFFLINE="1"; $env:TRANSFORMERS_OFFLINE="1"
python benchmarks\semantic-ids\sid02\build_embeddings.py --cohort all
python benchmarks\semantic-ids\sid02\eval_retrieval.py --cohort all --split validation
python benchmarks\semantic-ids\sid02\eval_retrieval.py --cohort all --split test
python benchmarks\semantic-ids\sid02\eval_lifecycle.py
python benchmarks\semantic-ids\sid02\eval_capacity.py
python benchmarks\semantic-ids\sid02\eval_timing.py
python benchmarks\semantic-ids\sid02\analyze_results.py
```

## Files

- `common.py` — paths, hashes, SciFact download/verification helpers.
- `prepare_cohorts.py` — builds frozen RELATE, SciFact and code-cohort manifests.
- `build_embeddings.py` — local MiniLM CPU embedding cache with model/text/array
  fingerprints.
- `eval_retrieval.py` — baselines, semantic prefix/adaptive/reconstruction/
  neighbour/multi-codebook/hybrid candidate strategies and paired bootstrap.
- `eval_lifecycle.py` — seed stability, catalogue growth, rebuild, unseen-item
  encoding, relation-projection change, versioned catalogue operations.
- `eval_capacity.py` — post-hoc validation-only capacity diagnostic (explicitly
  not used for test selection).
- `eval_timing.py` — measured retrieval-stage latency with shared query
  embedding stage separated.
- `analyze_results.py` — builds `key_summary.json` and `budget_curves.json`.

Raw embeddings and cohorts are written under ignored `.writer/sid02/`; only
manifests, summaries and result JSONs are committed under `evidence/sid02/`.
