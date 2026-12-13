# PetClinic cross-repository evaluation

This folder contains the camera-ready evaluation protocol. It is evaluation-only and does not change production APIs or graph schemas.

`petclinic_ground_truth.json` pins four repositories and defines three directed repository dependencies and six direct client-to-endpoint links. The endpoint-level universe is restricted to the six declared Spring service-client methods; browser-controller and facade predictions are outside that metric. Its annotation status is intentionally `pending_two_author_consensus`; a paper must not call it consensus ground truth until two human authors independently confirm the source evidence and record adjudication.

The preregistered linker settings are embedding threshold `0.70`, confidence threshold `0.25`, no candidate-pair cap, `google/gemini-2.5-flash-lite`, `sentence-transformers/all-mpnet-base-v2`, and temperature zero. Do not change them after inspecting predictions.

Each exported repetition is a JSON object with `run_id`, `completed_at`, `configuration`, `candidate_pairs`, and `relations`. Run the scorer from the repository root:

```powershell
python -m benchmark.cross_repo_eval.run_benchmark `
  --ground-truth benchmark/cross_repo_eval/petclinic_ground_truth.json `
  --run benchmark/cross_repo_eval/runs/run-1.json `
  --run benchmark/cross_repo_eval/runs/run-2.json `
  --run benchmark/cross_repo_eval/runs/run-3.json `
  --output benchmark/cross_repo_eval/results.json
```

The scorer rejects any repetition whose recorded settings differ from the preregistration. It reports repository- and endpoint-level precision, recall, F1, candidate recall, and complete false-positive/false-negative keys for manual inspection.

Clean detached checkouts at the pinned SHAs were indexed under the single project identifier `audoclyphia-camera-ready-petclinic-20260909`. The three raw traces are preserved under `runs/`; all three yielded the same metrics: repository P/R/F1 = 1.00/1.00/1.00 and endpoint P/R/F1 = 0.714/0.833/0.769, with candidate recall 0.833. Each repetition had 5 endpoint true positives, 2 false positives, and 1 false negative. `manual_error_audit.json` records the source-level inspection of every unique error. These are source-audited provisional results until the two required human authors record independent confirmation of the reference set.

## Verify the frozen camera-ready package

From the workspace root, validate the paper source, evidence counts, metrics,
and recorded SHA-256 hashes with:

```powershell
python indexing-pipeline/benchmark/cross_repo_eval/verify_camera_ready.py
```
