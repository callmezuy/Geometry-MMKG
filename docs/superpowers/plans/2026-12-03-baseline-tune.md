# Baseline Tune (NativE, SNAG, MoMoK) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** tune NativE, SNAG and MoMoK under criterion 5 (6-point grid from the author config, edge and convergence rules, epoch budget rule, test once) and run their official seeds, from Molab notebooks that run a restartable background queue.

**Architecture:** the shared evaluator `ValidSelector.py` (NativE / SNAG) gains the half tie rule, query batching, a run record and learnable-only checkpoints; the three training scripts gain four protocol flags (`skip_test`, `best_ckpt`, `test_only`, `record`). Pure rules live in `scripts/baseline_tune.py` (grids, ladders, budgets, choose / edge / convergence / reuse); run specs, commands and HF paths in `scripts/baseline_runs.py`; one background runner `scripts/baseline_molab_run.py` executes a queue for any baseline; notebooks only launch it and show summaries (`scripts/baseline_tune_summary.py`, `scripts/e5_summary.py`).

**Tech Stack:** Python, PyTorch, NumPy, SciPy, marimo, huggingface_hub; OpenKE C++ lib (NativE / SNAG, Linux only).

**Spec:** `docs/superpowers/specs/2026-12-03-baseline-tune-design.md` (approved 03/12/2026).

## Global Constraints

- No architecture change in any baseline (RESEARCH_PLAN P3). Allowed kinds only: data loading, evaluation protocol, checkpoint selection, seed, existing flags. Every change is listed in `baselines/PROVENANCE.md`; MoMoK changes go through `baselines/patches/MoMoK.diff`.
- With the new flags left at their defaults (`skip_test 0`, `best_ckpt ''`, `test_only ''`, `record ''`), every existing command behaves as before, except the tie rule (half rank; identical for continuous scores).
- Grids (spec 5.2), exact values:
  - NativE: lr {3e-5, 1e-4, 3e-4}, ladder {3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3}; margin {4, 8}, ladder {1, 2, 4, 8, 16, 32}; fixed dim 250, batch 1024, neg 128, mu 1e-4, lrg 1e-4.
  - SNAG: lr as NativE; margin {12, 24}, ladder {3, 6, 12, 24, 48, 96}; fixed = author MKG-Y command: dim 128, batch 1024, neg 32, num_proj 1, use_intermediate 0, joint_way Mformer_hd_mean, noise_ratio 0.2, mask_ratio 0.7, noise_update epoch, add_noise 1, num_hidden_layers 1, num_attention_heads 2, lrg not passed (default 1e-3); `-use_pool 0` when the dataset name has no "MKG", else 1.
  - MoMoK: lr {1.5e-4, 5e-4, 1.5e-3}, ladder {1.5e-5, 5e-5, 1.5e-4, 5e-4, 1.5e-3, 5e-3, 1.5e-2}; mu {1e-4, 1e-3}, ladder {1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1}; fixed dim 300, batch 1024, other README values.
  - Author point: NativE (1e-4, 4), SNAG (1e-4, 12), MoMoK (5e-4, 1e-4). EXTRA_STEPS = 2.
- Cells (spec 5.1): NativE FB15k-237-IMG {control, dmean}, MKG-Y {control, dmean}, Spatial-VRD-Trans {control, dmean, dstat}; SNAG and MoMoK the three datasets × {control, dmean}.
- Valid every: NativE 50, SNAG 100 (patience 10 = author early stop), MoMoK 100.
- Budget rule: B = min b in (500, 1000, 2000, 4000, 8000) with b ≥ 1.5·E; E = first evaluation (completed epochs) with valid MRR ≥ best − 0.002; only when converged (best epoch ≤ 0.9 × epochs run, or early stopped). Known: native/FB15k-237-IMG 500, momok/FB15k-237-IMG 1000, momok/MKG-Y 4000. One B per (baseline, dataset).
- Epochs in every record are completed epochs (1-based): NativE / SNAG ValidSelector epoch e → e + 1.
- Run record (JSON, one per run, spec 5.9): the training script writes `every`, `history`, `best_epoch`, `best_valid_mrr`, `stopped_early`, `epochs`, `seconds`, `tested`, `args`; the runner (Task 6) adds `baseline`, `dataset`, `scenario`, `kind`, `lr`, `axis2`, `seed`, `config_tag`, `command`, `commit` before upload. Reused runs (Task 9) add `reused: true` and `test_ranks` (HF path of their existing rank file). Tasks 4, 8 read only these keys.
- Selection: highest valid MRR; tie (|Δ| < 1e-12) → smaller lr, then smaller axis-2 value. Convergence: chosen best epoch > 0.9 × B and not early-stopped → one rerun at 2B (tag suffix `-ep<2B>`).
- Seeds: tune 42. Official: seed 42 = tune run of the chosen config (test once from its checkpoint); seeds 43, 44 on FB15k-237-IMG and Spatial-VRD-Trans; MKG-Y seed 42 only.
- HF (`callmezuy/geometry-mmkg-results`, dataset repo): write only `<b>-tune/`, `<b>-e3/`, `<b>-smoke/` with `<b>` ∈ {native, snag, momok}. Never write `native/`, `momok/`, `snag/`, `geometry-*`, `feature-transe-*`.
- Tie rule: rank = 1 + #better + ½ #equal, true answer and other true answers excluded. Rank mismatch Python vs C++ above 1e-4 MRR → exit code 4, queue stops.
- Code, comments, commit messages in English. Tests are plain scripts (`python tests/test_x.py`, the `if __name__ == "__main__"` runner of the other test files; pytest not installed). TDD.
- Commits: local, one per task, only this plan's files. No push, no HF upload, no Molab run (Task 10 lists the user's Molab steps). Do not touch `docs/superpowers/handoffs/`, `notebooks/native-db15k-sanity.py`, `notebooks/snag-mkgy-sanity.py`, `scripts/momok_molab_run.sh`'s existing queue entries.

## Review Focus

- A tune or author run must never produce a test rank file or test metric (Task 2, Task 3 tests: `tested` false, no rank file).
- A run killed by the 12-hour limit must not count as done: "done" = record JSON present on HF, uploaded only after exit 0 (Task 6 test with a failing fake command).
- Pruning removes only non-chosen checkpoints of a cell whose choice is final; never the chosen one, never another cell (Task 6 test with a fake API).
- Base / edge modes for a (baseline, dataset) without a budget must refuse with a clear message, not guess (Task 5 test).
- Batched and per-query evaluation must give identical ranks; a float-tie difference is reported, never tolerated (Task 1 test; Task 10 smoke compares on real models).

---

### Task 1: ValidSelector / Tester: half rule, batching, record, learnable checkpoint

**Files:** Modify `baselines/NativE/mmkgc/config/ValidSelector.py` and its identical copy `baselines/SNAG/SNAG_MKGC/mmkgc/config/ValidSelector.py`; `_filtered_rank` / `_write_ranks` in both `mmkgc/config/Tester.py`. Test: `tests/test_valid_selector.py`.

**Interfaces — Produces:**
- `filtered_rank(score, true_id, true_set) -> float` (lower score is better): `1 + #lower + 0.5 * #equal`, excluding `true_id` and `true_set`.
- `ValidSelector(in_path, split="valid2id.txt", every=10, patience=0, max_triples=0, seed=0, log=print, batch=64)`; `evaluate(model)` scores up to `batch` queries per `predict` call; `step` / `restore_best` unchanged in behaviour.
- `ValidSelector.record() -> dict`: `{"every", "history": [[epoch + 1, mrr], ...], "best_epoch": best_epoch + 1, "best_valid_mrr", "stopped_early": bool, "n_valid"}`.
- `ValidSelector.save_best(path)`: `torch.save` of `best_state` (trainable parameters + buffers).
- `load_learnable(model, path)`: module-level; `load_state_dict(strict=False)` after checking every key exists in the model; raises `RuntimeError` on unknown keys.
- `write_record(path, selector, extra: dict)`: JSON = `selector.record()` merged with `extra`.
- `Tester._filtered_rank` delegates to `ValidSelector.filtered_rank`; `Tester._write_ranks` returns `abs(mrr_cpp - mrr_py)` and prints `RANK MISMATCH` when it exceeds `1e-4`.

- [ ] **Step 1: Write the failing tests** in `tests/test_valid_selector.py` (keep `test_valid_selector`):
  - `test_half_rank`: score `[0.5, 0.2, 0.5, 0.5, 0.9]`, true 0, true_set `{0, 3}` → `2.5` (1 + 1 lower + ½·1 equal, entity 3 filtered).
  - `test_batched_equals_per_query`: `ToyKGE` with integer-valued embeddings (forces ties); `evaluate` with `batch=1` and `batch=7` give equal metric dicts and equal internal ranks (expose via a `_ranks(model)` helper used by `evaluate`).
  - `test_record_epochs_are_completed`: two `step` calls at epochs 49 and 99 → `record()["history"]` epochs `[50, 100]`, `best_epoch` ∈ {50, 100}.
  - `test_save_load_learnable`: `save_best` then `load_learnable` into a fresh `ToyKGE` → `predict` equal; frozen table not in the file; unknown key → `RuntimeError`.
  - `test_tester_delegates`: both `Tester.py` files contain `from .ValidSelector import filtered_rank` (text check; the C++ lib cannot load here).
- [ ] **Step 2:** `python tests/test_valid_selector.py` → FAIL (`filtered_rank` returns int / no `record`).
- [ ] **Step 3:** Implement in NativE's `ValidSelector.py`, copy byte-identical to SNAG; edit both `Tester.py`. Update the module docstring (tie rule now half).
- [ ] **Step 4:** `python tests/test_valid_selector.py` → PASS (includes the existing identical-copies assertion).
- [ ] **Step 5:** Commit `ValidSelector / Tester: half tie rule, batched valid, run record, learnable checkpoint`.

### Task 2: NativE and SNAG protocol flags

**Files:** Modify `baselines/NativE/args.py`, `baselines/NativE/run_adv_wgan_gp.py`, `baselines/SNAG/SNAG_MKGC/args.py`, `baselines/SNAG/SNAG_MKGC/run_mmkgc.py`, `baselines/PROVENANCE.md`. Test: `tests/test_baseline_flags.py` (new).

**Interfaces — Consumes:** Task 1 (`write_record`, `save_best`, `load_learnable`, `_write_ranks` return value). **Produces** (both scripts):
- `-skip_test` int {0, 1} default 0: no Tester run, no rank file.
- `-best_ckpt` str default '': after training, `selector.save_best(path)`.
- `-test_only` str default '': skip training; build the model from data, `load_learnable(kge_score, path)`, test once, write `-rank_file`.
- `-record` str default '': `write_record(path, selector, {"epochs": args.epoch, "seconds": ..., "tested": bool, "args": vars(args)})`.
- Exit code 4 when `_write_ranks` reports a mismatch > 1e-4 (after files are written).
- SNAG `-test_only` must not go through the `<save>-MRR<x>` reload path.

- [ ] **Step 1: Write the failing test** `tests/test_baseline_flags.py`: for each `args.py` (import alone with `sys.argv` patched): defaults `skip_test == 0`, `best_ckpt == test_only == record == ''`; `-skip_test 1 -record r.json` parse. Text checks on each run script: references `args.skip_test`, `args.test_only`, `args.best_ckpt`, `args.record`, `sys.exit(4)`.
- [ ] **Step 2:** `python tests/test_baseline_flags.py` → FAIL.
- [ ] **Step 3:** Implement; add the four flags and the tie rule to `PROVENANCE.md` under "evaluation protocol".
- [ ] **Step 4:** `python tests/test_baseline_flags.py` and `python tests/test_valid_selector.py` → PASS.
- [ ] **Step 5:** Commit `NativE / SNAG: skip_test, best_ckpt, test_only, record flags`.

### Task 3: MoMoK protocol flags (patch)

**Files:** MoMoK checkout `train.py` (make one with `python scripts/setup_baseline.py momok --dest <dir>`), regenerate `baselines/patches/MoMoK.diff` (LF, `git -C <dir> diff`), `baselines/PROVENANCE.md`. Test: `tests/test_momok_patch.py`.

**Interfaces — Produces** (`train.py`, ints because `parse_args` types flags from defaults): `--skip_test 0/1`, `--best_ckpt ''` (save `best_state`), `--test_only ''` (load state dict, `get_protocol_metrics(model, 'test', rank_file=...)`, exit), `--record ''` (JSON: `every`, `history` [[epoch, MRR]] already 1-based, `best_epoch`, `best_valid_mrr`, `stopped_early` false, `epochs`, `seconds`, `tested`, `args` without tensors). The record survives `--resume` (history saved in the resume state).

- [ ] **Step 1: Write the failing test** `test_flags_end_to_end` (skipped without `MOMOK_DIR` or CUDA; `train.py` calls `torch.cuda.set_device`): tiny dataset written in the format `utils/data_util.load_data` reads, name containing `FB15K-237` and not `MKG`; run 1: `--epochs 2 --eval_freq 1 --skip_test 1 --best_ckpt b.pth --record r.json` → no rank file, `history` epochs `[1, 2]`, `tested` false; run 2: `--test_only b.pth --rank_file t.csv` → rank file exists; run 3 (same seed, normal) → its test MRR equals run 2's within 1e-6. Also: resume after epoch 1 gives the same `history` as run 1.
- [ ] **Step 2:** `MOMOK_DIR=<dir> python tests/test_momok_patch.py` → FAIL.
- [ ] **Step 3:** Implement in the checkout; regenerate the diff; `python scripts/setup_baseline.py momok --dest <fresh dir>` applies it cleanly.
- [ ] **Step 4:** `MOMOK_DIR=<dir> python tests/test_momok_patch.py` → PASS (old tests included).
- [ ] **Step 5:** Commit `MoMoK patch: skip_test, best_ckpt, test_only, record flags`.

### Task 4: `scripts/baseline_tune.py` (rules)

**Files:** Create `scripts/baseline_tune.py`. Test: `tests/test_baseline_tune.py`.

**Interfaces — Produces:**
- `SPECS: dict[str, dict]` per baseline: `axis2` ("margin" | "mu"), `lr_grid`, `lr_ladder`, `axis2_grid`, `axis2_ladder`, `author` (lr, axis2), `author_epochs` (NativE 1000, SNAG 8000, MoMoK 2000), `valid_every`, `early_stop` (SNAG only). Values: Global Constraints.
- `CELLS: dict[str, dict[str, tuple[str, ...]]]`; `BUDGETS: dict[tuple[str, str], int]` (the three known values); `BUDGET_LADDER = (500, 1000, 2000, 4000, 8000)`; `OFFICIAL_SEEDS = {"FB15k-237-IMG": (43, 44), "Spatial-VRD-Trans": (43, 44), "MKG-Y": ()}`.
- `config_tag(baseline, lr, a2, epochs=None, budget=None) -> str`: `f"lr{lr:g}-m{a2:g}"` (margin) or `f"lr{lr:g}-mu{a2:g}"`, plus `f"-ep{epochs}"` when `epochs` is given and differs from `budget`.
- `budget_rule(history, epochs_run, stopped_early, allow_lower_bound=False) -> dict(E, B, converged, lower_bound)`; not converged → `B=None`, unless `allow_lower_bound` → `B=epochs_run`, `lower_bound=True`.
- `choose(records) -> dict | None` (records: dicts with `lr`, `axis2`, `epochs`, `best_valid_mrr`, `best_epoch`, `stopped_early`).
- `edge_points(baseline, tested, chosen) -> list[dict(lr, axis2, axis, edge)]` (rule of `tune_summary.edge_points`, generalised to the baseline's ladders and base grid).
- `convergence_rerun(chosen, records, budget) -> int | None` (2·budget once).
- `reusable(record, budget) -> bool`: seed 42, author point, `best_epoch ≤ budget`.

- [ ] **Step 1: Write the failing tests:**
  - `test_grids_contain_author_point` for the three baselines.
  - `test_budget_known_values`: NativE FB15k Control history (completed epochs 50..1000; MRRs 0.3313 0.3369 0.3400 0.3393 0.3396 0.3379 0.3385 0.3378 0.3388 0.3400 0.3387 0.3384 0.3394 0.3381 0.3389 0.3362 0.3383 0.3397 0.3379 0.3370) → E 150, B 500; MoMoK FB15k (100..2000: 0.078 0.272 0.339 0.358 0.362 0.3631 0.362 0.362 0.360 0.359, then 0.358 falling to 0.356 at 2000) → E 500, B 1000; MoMoK MKG-Y run 5 (1100..4000 from RESEARCH_PLAN P4.0, peak 0.3492 at 2000) → E 1900, B 4000; MoMoK MKG-Y run 4 (best at 2000 of 2000) → converged False, B None; same with `allow_lower_bound` → B 2000, lower_bound True.
  - `test_choose_tie_break`: equal MRR → smaller lr; equal lr → smaller axis2.
  - `test_edge_points`: chosen at the low lr edge → one point a step lower; after two steps beyond the base grid → none; MoMoK lr ladder steps around 5e-4.
  - `test_convergence_rerun`: best 460 of 500 → 1000; best 300 → None; rerun already present → None; SNAG early-stopped → None.
  - `test_config_tag`: `config_tag("native", 1e-4, 4.0)` == `"lr0.0001-m4"`; `config_tag("momok", 5e-4, 1e-4, 1000, 1000)` == `"lr0.0005-mu0.0001"`; with epochs 2000, budget 1000 → suffix `-ep2000`.
- [ ] **Step 2:** `python tests/test_baseline_tune.py` → FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** → PASS.
- [ ] **Step 5:** Commit `baseline_tune: grids, budget rule, choose / edge / convergence / reuse`.

### Task 5: `scripts/baseline_runs.py` (specs, commands, paths, queue)

**Files:** Create `scripts/baseline_runs.py`. Test: `tests/test_baseline_runs.py`.

**Interfaces — Consumes:** Task 4. **Produces:**
- `@dataclass RunSpec(baseline, dataset, scenario, lr, axis2, epochs, seed, kind)`; `kind` ∈ {"author", "tune", "test", "formal", "smoke"}.
- `dataset_name(baseline, dataset, scenario) -> str`: NativE `f"{dataset}__{scenario}"` (as `notebooks/native.py`); SNAG `f"{dataset}-v0__{scenario}"`; MoMoK the default name of `prepare_momok_data.py` (`FB15K-237-branch-<dataset>-v0[-Dmean]`, MKG-Y spelled `mkg-Y`, reuse its function, do not re-derive).
- `stem(spec) -> str` = `f"{b}_{dataset}_{scenario}_{config_tag}_seed{seed}"`.
- `hf_dir(spec) -> str`: author / tune → `f"{b}-tune/{dataset}/{scenario}/{config_tag}"` (author runs carry `-ep<author_epochs>`); test / formal → `f"{b}-e3/{dataset}/{scenario}"`; smoke → `f"{b}-smoke/{dataset}/{scenario}"`.
- `command(spec, paths: dict) -> list[str]`: the full command (fixed values of Global Constraints, `-select_on valid`, valid cadence, SNAG `-patience 10`, `-use_pool`); author / tune add `skip_test 1`, `best_ckpt`, `record`; test → `test_only <ckpt>` + `rank_file`; formal → `record` + `rank_file`; smoke → 2 epochs, valid every 1.
- `plan_runs(baseline, dataset, scenario, mode, records, epochs=None) -> list[RunSpec]`, `mode` ∈ {"author", "base", "edge", "converge", "test", "formal", "smoke"}; `base` / `edge` / `converge` raise `ValueError("no epoch budget for <b>/<dataset>: run mode author first")` when `BUDGETS` lacks the pair; `base` skips the author point when `reusable`; `author` only for `control`, `epochs` overrides `author_epochs` (SNAG cap, spec 5.3); `test` returns [] when the chosen record is `reused` (its `test_ranks` is the official seed 42).
- `pending(specs, remote_files: set[str]) -> list[RunSpec]`: done = `f"{hf_dir}/record_{stem}.json"` present (formal / test: the rank file).
- `runner_command(baseline, datasets, scenarios, mode) -> list[str]` (what notebooks launch).

- [ ] **Step 1: Write the failing tests:** commands contain the exact fixed values per baseline; SNAG FB15k `-use_pool=0`, MKG-Y `-use_pool=1`; tune commands have skip_test and no rank file; `plan_runs("snag", "MKG-Y", "control", "base", [])` raises the budget message; `plan_runs("native", "FB15k-237-IMG", "control", "base", [reusable author record])` returns 5 specs; `"formal"` on MKG-Y returns []; on FB15k returns seeds 43, 44 with the chosen config's epochs; `pending` skips a spec whose record is in the remote set; every `hf_dir` starts with `native-`, `snag-` or `momok-`.
- [ ] **Step 2:** `python tests/test_baseline_runs.py` → FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** → PASS.
- [ ] **Step 5:** Commit `baseline_runs: run specs, commands, HF paths, queue planning`.

### Task 6: `scripts/baseline_molab_run.py` (background runner)

**Files:** Create `scripts/baseline_molab_run.py`; create `scripts/native_data.py` (NativE data preparation, the logic of the data cell of `notebooks/native.py` as a function; the notebook is not changed). Test: `tests/test_baseline_runner.py`.

**Interfaces — Consumes:** Tasks 4, 5; `prepare_snag_data.py`, `prepare_momok_data.py`, `setup_baseline.py`, `native_dstat.py`, `momok_hf.py`. **Produces:**
- CLI `python scripts/baseline_molab_run.py <baseline> --datasets ... --scenarios ... --mode ... [--epochs N] [--dry-run]`; env `HF_TOKEN`, `REPO_ROOT`; logs and `progress.txt` under `/marimo/runs/<b>/`.
- `--dry-run` prints each pending command with an estimated duration (seconds / epochs of any record of the same baseline and dataset on HF, else "unknown") and `WARN > 11 h` above 11 hours (spec 5.3: report before running, never cut silently).
- Before upload the runner adds the RunSpec fields, `command` and `commit` (`git rev-parse HEAD` of `REPO_ROOT`) to the record (Global Constraints, run record).
- Mode `test` also writes `cell.json` to `<b>-e3/<dataset>/<scenario>/`: chosen `config_tag`, its `epochs`, the budget, the list of tune runs considered.
- `native_data.prepare(dataset, data_dir, native_dir, repo_root) -> dict[str, str]` (scenario → NativE dataset name), same checks as the notebook cell.
- Per baseline `setup()` (lib build + `unidecode` for SNAG; `setup_baseline.py momok` for MoMoK) and `prepare(dataset, scenario)`.
- `run_queue(specs, api, execute) -> list[dict]`: for each pending spec: run, then on exit 0 upload `record_*.json`, log, checkpoint (author / tune) or rank + record (test / formal) to `hf_dir`; on non-zero exit upload nothing for that spec and continue, except exit 4 (stop the queue); MoMoK runs restore / back up their resume state through `momok_hf.py` (run name = `stem`).
- `prune_cell(api, baseline, dataset, scenario, chosen_tag)`: after mode `test` of a cell, delete every `ckpt_*` under `<b>-tune/<dataset>/<scenario>/` except the chosen config's, then `permanently_delete_lfs_files` as `cmr_hf.prune`.
- Every subprocess gets `PYTHONUNBUFFERED=1`.

- [ ] **Step 1: Write the failing tests** with a fake `api` (records upload / delete calls) and a fake `execute` returning chosen exit codes: exit 0 → record (with `config_tag`, `lr`, `axis2`, `command`, `commit`), log, ckpt uploaded to `hf_dir`; dry-run on a fake record of 7.6 s/epoch × 8000 epochs prints `WARN > 11 h`; exit 1 → nothing uploaded, next spec runs; exit 4 → queue stops; a spec already done remotely is skipped; `prune_cell` deletes only the non-chosen checkpoints of that cell; `--dry-run` prints the commands of `plan_runs` and runs nothing.
- [ ] **Step 2:** `python tests/test_baseline_runner.py` → FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** → PASS.
- [ ] **Step 5:** Commit `baseline_molab_run: restartable background queue for NativE, SNAG, MoMoK`.

### Task 7: Notebooks

**Files:** Modify `notebooks/native.py` (new section at the end), `notebooks/momok.py` (new section; this also commits the pending run-7 description edit already in the working tree); create `notebooks/snag.py`.

**Interfaces — Consumes:** `baseline_runs.runner_command`, `baseline_tune_summary` (Task 8 renders when present; until then the summary cell shows the file list).
- Each section: dataset and scenario multiselects (cells of `CELLS`), mode dropdown (author / base / edge / converge / test / formal / smoke), HF token, ▶ launches `runner_command(...)` detached (pid file, as `notebooks/momok.py`), a progress cell reading `progress.txt`, a summary cell. Existing cells and defaults unchanged.
- `notebooks/snag.py`: clone / pull, lib build, `unidecode`, then the same section; Vietnamese UI text like the other notebooks.

- [ ] **Step 1:** Implement.
- [ ] **Step 2:** `python -c "import ast,sys; [ast.parse(open(f, encoding='utf-8').read()) for f in sys.argv[1:]]" notebooks/native.py notebooks/momok.py notebooks/snag.py` → no error; `git diff notebooks/native.py` shows only appended cells.
- [ ] **Step 3:** Commit `notebooks: baseline tune sections (NativE, MoMoK) and SNAG notebook`.

### Task 8: Summaries and the reading rule

**Files:** Create `scripts/baseline_tune_summary.py`, `scripts/e5_summary.py`. Test: `tests/test_baseline_summaries.py`.

**Interfaces — Consumes:** Task 4; `e3_summary.pair_stats`, `e3_summary.verdict`, `e3_summary._rr`.
- `baseline_tune_summary.summarize(root, baseline, dataset, scenario) -> dict(runs, chosen, edge, rerun, budget)` + markdown; CLI `--root <local copy of <b>-tune/> --baseline ...`.
- `e5_summary.summarize(root, baseline, datasets) -> dict`; pairs `dmean − control` on every dataset, `dstat − control` (NativE, Spatial-VRD-Trans); `read_c2(verdicts_fb, verdict_mkgy) -> str` per spec 6 (any "yes" → "narrow C2"; none "yes" and none "unclear" → "C2 extends"; else "not refuted"); NativE dstat per RESEARCH_PLAN 3.2 point 4 (one dataset, "yes" suffices). CLI writes `.md` and `.json`.

- [ ] **Step 1: Write the failing tests** on synthetic records / rank files: tune summary picks the tie-broken best and lists edge points; `read_c2` on the four branches ("equal"+"equal", "equal"+"yes (negative)" → extends; "yes"+any → narrow; "equal"+"unclear" → not refuted); `e5_summary` verdicts equal `pair_stats` on the same ranks.
- [ ] **Step 2:** `python tests/test_baseline_summaries.py` → FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** → PASS.
- [ ] **Step 5:** Commit `baseline summaries: tune table and E5 reading rule`.

### Task 9: Records for reused runs

**Files:** Create `scripts/baseline_records.py`. Test: `tests/test_baseline_records.py`.

**Interfaces — Produces:**
- `from_native_log(log_path) -> dict` (parses `[ValidSelector] epoch X: valid MRR Y`, epochs + 1), `from_momok_log(log_path) -> dict` (`Epoch: N` + `val_MRR`), both in the run-record format (Global Constraints) with `"reused": true`, `"tested": true`, `test_ranks` = HF path of the run's existing test rank file (`native/...`, `momok/...`; read only, never moved).
- MoMoK VRD-Trans: the record merges run 7 (epochs 100–1300) with run 6 (1400–2000), and says so (`"sources"`).
- CLI writes the records to a local folder laid out as `hf_dir` (upload is the user's step).
- Reuse of the NativE FB15k-237-IMG runs needs zero tied candidates on valid and test for their checkpoint: `scripts/baseline_molab_run.py --mode reuse-check` (added here) loads the full old checkpoint, counts ties with `filtered_rank`, writes `ties` into the record; any tie → not reusable (runner then plans the author point as a normal run).

- [ ] **Step 1: Write the failing tests** on log excerpts copied from the HF logs (NativE FB15k Control: first lines through epoch 149; MoMoK FB15k run 3): parsed history, best epoch (NativE 0-based 499 → 500; MoMoK 600), budget via Task 4 equals the known value.
- [ ] **Step 2:** → FAIL. **Step 3:** Implement. **Step 4:** → PASS.
- [ ] **Step 5:** Commit `baseline_records: records for reused author runs`.

### Task 10: Documentation and Molab hand-over

**Files:** `RESEARCH_PLAN.md` (P3 table criteria 3, 5, 6 status; P3.3, P3.6 machinery; P4.0 budget rule for all three, known B, new hour table from spec 5.10; section 3.2 and E5: the reading rule of spec 6), `baselines/PROVENANCE.md` (if not complete), `CONTRIBUTING.md` (short "baseline tune on Molab" section, including: a new B is added to `BUDGETS` in `scripts/baseline_tune.py` and to P4.0 in one commit, before any `base` run of that pair).

- [ ] **Step 1:** Edit the docs; run every test file: `for f in tests/test_*.py; do python $f || echo FAIL $f; done` → no FAIL (MoMoK tests skip without `MOMOK_DIR`).
- [ ] **Step 2:** Commit `docs: baseline tune machinery, budgets, Molab steps`.
- [ ] **Step 3 (user, on Molab, after approval to push):** per baseline, mode `smoke` on MKG-Y control: record, checkpoint and rank files appear under `<b>-smoke/`; the log shows `Rank check` without mismatch, and the batched valid MRR equals a per-query evaluation (`--batch 1`) of the same checkpoint. Then mode `reuse-check` (NativE FB15k), mode `author` for the missing author runs (SNAG: `--dry-run` first with the s/epoch of the smoke run; `--epochs` = 8000 if under 11 h, else the largest ladder value under 11 h); B goes into `BUDGETS` and P4.0 before any `base` run.
