# Baseline +Dstat Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** give the baselines the 9 depth statistics without the depth vector: Feature-TransE variant `depth_stats_only` with tune and official test runs through the existing GeometryMMKG machinery (model parameter), the pre-registered reading rule in `e3_summary.py`, and a NativE `dstat` scenario on Spatial-VRD-Trans built at the data layer (`dconcat` removed).

**Architecture:** `train.py` gains `depth_stats_only` for Feature-TransE and one stem rule (`run_stem`). A new `scripts/model_runs.py` holds the per-model folder names, the options-tag prediction and the tune-point builder the notebook calls. `e3_cells.py` and `e3_summary.py` take `model` (default `geometry`, behaviour unchanged). A new `scripts/native_dstat.py` builds and checks the NativE table. Notebook cells call these modules.

**Tech Stack:** Python, PyTorch, NumPy, SciPy, marimo, huggingface_hub.

**Spec:** `docs/superpowers/specs/2026-11-28-baseline-dstat-design.md`

## Global Constraints

- Feature-TransE architecture unchanged (concat → Linear → ReLU → Dropout → Linear → L2 norm → TransE L1); only its input changes. No change to `baselines/`, the tune grid / edge / convergence rules, checkpoint selection, epoch budgets, v0 data.
- Every GeometryMMKG name, folder, `train.py` command and `e3_cell.json` content stays identical character for character when `model` is left at its default.
- Feature-TransE folders on HF: `feature-transe-tune/<ds>/<variant>/<cfg>/`, `feature-transe-e3/<ds>/<cell>/`. Never write `geometry-tune/`, `geometry-e1/`, `geometry-e2/`, `geometry-e2b/`, `geometry-e3/`; in `native/` only new files.
- Feature-TransE cells: MMSG (`Spatial-VRD`, `Spatial-VRD-Trans`, `Spatial-VG`) `no_depth`, `depth`, `depth_stats_only`; MMKG (`FB15k-237-IMG`, `FB15K-237-ind`, `MKG-Y`) `no_depth`, `depth`. Seeds = `e3_cells.SEEDS` (42, 43, 44; MKG-Y and Spatial-VG 42 only). Seed-42 gate `--expect-valid` as E3.
- Reading rule (spec section 6) on Spatial-VRD and Spatial-VRD-Trans only; Spatial-VG reported only.
- NativE `dstat` only on Spatial-VRD-Trans; table `[N, 777]` = `ent_rgb_emb.pt` ‖ `load_depth_stats` z; exact sha256 on the two inputs, tolerance (rtol ≈ 1e-6) on mean / std, exact counts; output sha256 recorded, never a gate; a failed check disables only `dstat`.
- Code, comments, commit messages in English. Tests are plain scripts (`python tests/test_x.py`; pytest is not installed), each with the `if __name__ == "__main__"` runner of the other test files. TDD: test first, see it fail.
- Commits: local, one per task, only this plan's files/hunks (other sessions may hold uncommitted files, e.g. `docs/superpowers/specs/2026-11-28-e6-relation-groups-design.md`, `docs/superpowers/handoffs/`). No push, no HF upload. Do not touch `notebooks/momok.py`, `scripts/momok_molab_run.sh` or the MoMoK passages of `RESEARCH_PLAN.md`.
- Notebook code that may be sent over pair execute must be ASCII; Vietnamese UI text in the notebook files is fine (written with the editor).

## Review Focus

- Feature-TransE `depth_stats_only` on a knowledge graph (or with `--depth-stats none`) must stop with a clear message, never run as `no_depth` (Task 1 test).
- A Feature-TransE stem with tag `base` (no tag in the file name) must be the name `train.py` actually writes, or E3 never finds a finished seed and re-runs it (Task 2 end-to-end test, Task 3 stem test).
- Existing GeometryMMKG `e3_cell.json` files on HF must still pass `check_cell_record`: a GeometryMMKG record gains no key (Task 3 test on the exact key set).
- Selecting Feature-TransE must never produce a path under `geometry-*` (Task 2 test over every FT path).
- The NativE table rebuilt on Molab differs from the laptop by an ulp: pass; a different input file or a wrong count: fail with the reason (Task 5 tests).

---

### Task 1: Feature-TransE `depth_stats_only` and `train.run_stem`

**Files:** Modify `core/models/feature_transe.py` (`__init__` check, docstring provenance), `scripts/train.py` (`FT_VARIANTS`, `parse_args`, `main` stem + missing-statistics exit, module docstring, `--variant` help). Test: `tests/test_feature_transe.py`, `tests/test_train_cli.py`.

**Interfaces — Produces:**
- `train.FT_VARIANTS` has keys `no_depth`, `depth`, `depth_stats_only` (encoding of use_depth / needs statistics: implementer's choice).
- `train.run_stem(model: str, dataset: str, variant: str, options_tag: str, seed: int, config: str | None = None) -> str` = `f"{MODEL_PREFIX[model]}_{dataset}_{variant}" + ("" if tag == "base" else f"_{tag}") + (f"_{config}" if config else "") + f"_seed{seed}"`; `main` builds its stem with it (passing `config_tag(args, budget_epochs)` only for `--tune`).

- [ ] **Step 1: Write the failing tests.**
  - `test_parameter_counts_match_the_collaborator_runs`: add `FeatureTransE(237, use_depth=False, depth_stats_dim=9)` → `1_959_936`; `FeatureTransE(237, use_depth=True, depth_stats_dim=9)` → `2_549_760`; the two existing counts unchanged.
  - In `test_depth_statistics_only_in_the_depth_variant` (rename `test_depth_statistics`) replace the "no_depth must not take depth statistics" block: `FeatureTransE(3, use_depth=False, depth_stats_dim=9)` builds and `uses_depth_stats`; `FeatureTransE(3, depth_stats_dim=-1)` → `ValueError`.
  - `test_depth_stats_only_forward`: `m = FeatureTransE(3, feature_dim=8, embed_dim=6, hidden_dim=5, use_depth=False, depth_stats_dim=9).eval()`; different `geo` → different output; different depth tensor → `torch.equal` outputs; `geo=None` or `[4, 5]` → `ValueError`.
  - `test_cli_variants_and_options`: `parse_args([... "--model", "feature_transe", "--variant", "depth_stats_only"])` → `depth_stats == "auto"`, `input_norm is False`.
  - `test_scene_graph_depth_stats_only_run`: tiny scene graph (`_tiny_dataset(scene_graph=True)` + `ent_depth_stats.pt` `[12, 9]`), `--dev --epochs 1 --valid-every 1 --batch-size 8` → `metrics_feature-transe_Spatial-VRD_depth_stats_only_dstat_seed42.json`, `model_kwargs["use_depth"] is False`, `model_kwargs["depth_stats_dim"] == 9`, `m["depth_stats"] is not None`.
  - `test_depth_stats_only_needs_statistics`: tiny MMKG `Tiny` (no table) → `SystemExit` whose message contains `"depth statistics"`; tiny `Spatial-VRD` with `--depth-stats none` → same.
  - `tests/test_train_cli.py::test_run_stem`: `run_stem("feature_transe", "Spatial-VRD", "no_depth", "base", 42) == "feature-transe_Spatial-VRD_no_depth_seed42"`; `run_stem("feature_transe", "Spatial-VRD", "depth", "dstat", 43, "lr0.001-do0.1") == "feature-transe_Spatial-VRD_depth_dstat_lr0.001-do0.1_seed43"`; `run_stem("geometry", "Spatial-VRD", "fixed", "inorm-ddrop0.3-tproj-dstat", 43) == "geometry_Spatial-VRD_fixed_inorm-ddrop0.3-tproj-dstat_seed43"`.
- [ ] **Step 2:** `python tests/test_feature_transe.py` and `python tests/test_train_cli.py` → FAIL (ValueError at construction / no `run_stem`).
- [ ] **Step 3: Implement.** Missing-statistics exit sits next to the GeometryMMKG one in `main` (after `load_depth_stats`), message `variant depth_stats_only needs depth statistics; <dataset> has none (or --depth-stats none)`. `no_depth` still forced to `--depth-stats none`. Provenance line dated 28/11/2026.
- [ ] **Step 4:** both test files pass; `python tests/test_depth_stats_boxnorm.py` and `python tests/test_e3_cells.py` still pass.
- [ ] **Step 5: Commit** `core/models/feature_transe.py scripts/train.py tests/test_feature_transe.py tests/test_train_cli.py` — "Feature-TransE: depth_stats_only variant (depth statistics without the depth vector)".

### Task 2: `scripts/model_runs.py` (folders, tag, tune points)

**Files:** Create `scripts/model_runs.py`, `tests/test_model_runs.py`. Modify `scripts/e3_cells.py` (`predicted_options_tag` becomes an import from `model_runs`, same name).

**Interfaces — Consumes:** `train.run_stem`, `train.MODEL_PREFIX`, `train.parse_args`, `train.resolve_depth_stats`, `train.options_tag`.

**Interfaces — Produces:**
- `MODELS = ("geometry", "feature_transe")`.
- `results_dir(model: str, kind: str) -> str`, kind ∈ {`tune`, `e3`} → `geometry-tune`, `geometry-e3`, `feature-transe-tune`, `feature-transe-e3`.
- `predicted_options_tag(args_list: list[str]) -> str` (moved verbatim from `e3_cells`).
- `tune_point(model, dataset, data_dir, variant, lr, dropout, work_dir, epochs=None) -> dict` with keys `cfg` (`f"lr{lr:g}-do{dropout:g}"` + `f"-ep{epochs}"` if epochs), `out` (`os.path.join(work_dir, "results", results_dir(model, "tune"), dataset, variant, cfg)`), `args` (list after the script path), `stem` (`train.run_stem(model, dataset, variant, predicted_options_tag(args), 42, cfg)`), `hf_subdir` (`f"{results_dir(model, 'tune')}/{dataset}/{variant}/{cfg}"`). `args` for geometry = exactly `["--data", data_dir, "--variant", variant, "--seed", "42", "--tune", "--lr", str(lr), "--dropout", str(dropout), "--out", out]` + `["--epochs", str(epochs)]` if epochs (the list the Tune cell builds today); Feature-TransE = the same list + `["--model", "feature_transe"]`.

- [ ] **Step 1: Write the failing tests** (`tests/test_model_runs.py`; data dirs: a temp `Spatial-VRD/` holding `ent_depth_stats.pt`, a temp `FB15k-237-IMG/` without it):
  - `test_results_dirs`: the four names above.
  - `test_geometry_tune_point_is_unchanged`: `tune_point("geometry", "Spatial-VRD", vrd, "fixed", 3e-4, 0.1, "/w")` → `stem == "geometry_Spatial-VRD_fixed_inorm-ddrop0.3-tproj-dstat_lr0.0003-do0.1_seed42"`, `args` equal to the literal list above with `out == os.path.join("/w", "results", "geometry-tune", "Spatial-VRD", "fixed", "lr0.0003-do0.1")`, `hf_subdir == "geometry-tune/Spatial-VRD/fixed/lr0.0003-do0.1"`; on FB15k `stem` has tag `inorm-ddrop0.3-tproj`; `epochs=200` → `cfg == "lr0.0003-do0.1-ep200"`, args end with `"--epochs", "200"`.
  - `test_feature_transe_tune_points`: on VRD `no_depth` → `"feature-transe_Spatial-VRD_no_depth_lr0.0003-do0.1_seed42"`, `depth` / `depth_stats_only` → `..._<variant>_dstat_lr0.0003-do0.1_seed42`; on FB15k `depth` → `"feature-transe_FB15k-237-IMG_depth_lr0.0003-do0.1_seed42"`; args end with `"--model", "feature_transe"`; for every FT point `out`, `hf_subdir` contain no `geometry`.
  - `test_feature_transe_stem_is_what_train_writes`: tiny scene graph named `Spatial-VRD` (reuse `test_feature_transe._tiny_dataset(scene_graph=True)` + `ent_depth_stats.pt`), for `no_depth` and `depth_stats_only`: `p = tune_point("feature_transe", "Spatial-VRD", d, v, 3e-4, 0.1, root, epochs=1)`, `train.main(p["args"] + ["--valid-every", "1", "--batch-size", "8"])` → `os.path.exists(os.path.join(p["out"], f"metrics_{p['stem']}.json"))`.
  - `tests/test_e3_cells.py::test_predicted_options_tag` keeps passing through the re-export.
- [ ] **Step 2:** `python tests/test_model_runs.py` → FAIL (no module).
- [ ] **Step 3: Implement** `scripts/model_runs.py` (docstring cites spec 5.2). Note: with `epochs` equal to the dataset budget `train.config_tag` drops the `-ep` suffix; the notebook passes `epochs` only for the convergence rerun (twice the budget), so `cfg` and `train.py` agree; in the end-to-end test the budget of `Spatial-VRD` is 100, so `epochs=1` gives `-ep1` on both sides.
- [ ] **Step 4:** `python tests/test_model_runs.py`, `python tests/test_e3_cells.py` → pass.
- [ ] **Step 5: Commit** `scripts/model_runs.py scripts/e3_cells.py tests/test_model_runs.py` — "model_runs: per-model folders, options tag and tune points".

### Task 3: `e3_cells.py` takes the model

**Files:** Modify `scripts/e3_cells.py`, `tests/test_e3_cells.py`.

**Interfaces — Consumes:** `model_runs.results_dir`, `train.run_stem`.

**Interfaces — Produces:**
- `FT_CELLS: dict[str, tuple[str, ...]]` (MMKG `("no_depth", "depth")`; the three MMSG sets `("no_depth", "depth", "depth_stats_only")`); `cells(model="geometry") -> dict` (`CELLS` or `FT_CELLS`). `CELLS`, `SEEDS` unchanged.
- `source_dir(dataset, cell, model="geometry")`: Feature-TransE → `f"{results_dir('feature_transe', 'tune')}/{dataset}"`.
- `resolve(results_dir, dataset, cell, model="geometry")`: for Feature-TransE the dict carries one extra key `"model": "feature_transe"`; the GeometryMMKG dict is unchanged (no `model` key). `cell_record` unchanged (inherits the key).
- `stem(dataset, variant, options_tag, seed, model="geometry")` = `train.run_stem(model, ...)`.
- `train_args(...)` unchanged signature; appends `["--model", "feature_transe"]` when `resolved.get("model") == "feature_transe"`.
- `e3_root(model="geometry") -> str` = `results_dir(model, "e3")`.

- [ ] **Step 1: Write the failing tests.**
  - `test_feature_transe_cells`: `sum(len(cells("feature_transe")[d]) * len(SEEDS[d]) for d in SEEDS) == 35`; `cells("feature_transe")["Spatial-VG"] == ("no_depth", "depth", "depth_stats_only")`; `cells() is CELLS`.
  - `test_feature_transe_resolve_record_args`: fake grid (helper `_grid` with `tag="dstat"`) under `<hf>/feature-transe-tune/Spatial-VRD/depth/` → `resolve(hf, "Spatial-VRD", "depth", model="feature_transe")` has `source_dir == "feature-transe-tune/Spatial-VRD"`, `model == "feature_transe"`; `cell_record(...)["model"] == "feature_transe"`; `train_args` contains `"--model", "feature_transe"`.
  - `test_geometry_record_keys_unchanged`: `set(cell_record(resolve(hf, "Spatial-VRD", "fixed"), None, None, "c"))` equals exactly `{"dataset", "cell", "variant", "lr", "dropout", "epochs", "source_dir", "source_file", "tune_code_commit", "options_tag", "n_configs", "expected", "lower_bound", "depth_stats", "table_sha256", "e3_code_commit"}`; geometry `train_args` has no `--model`.
  - `test_feature_transe_stems_and_tags`: `stem("Spatial-VRD", "no_depth", "base", 43, model="feature_transe") == "feature-transe_Spatial-VRD_no_depth_seed43"`, `stem("Spatial-VRD", "depth_stats_only", "dstat", 42, model="feature_transe") == "feature-transe_Spatial-VRD_depth_stats_only_dstat_seed42"`; `predicted_options_tag(train_args(<FT resolved>, ...))` → `"base"` for `no_depth` (VRD), `"dstat"` for `depth` (VRD), `"base"` for `depth` (FB15k dir); `e3_root("feature_transe") == "feature-transe-e3"`, `e3_root() == "geometry-e3"`.
- [ ] **Step 2:** `python tests/test_e3_cells.py` → FAIL.
- [ ] **Step 3: Implement.** Module docstring: one paragraph on the model parameter (spec 5.3).
- [ ] **Step 4:** `python tests/test_e3_cells.py` → every test passes, the old ones unchanged.
- [ ] **Step 5: Commit** `scripts/e3_cells.py tests/test_e3_cells.py` — "E3 cells: Feature-TransE cells, folders and records".

### Task 4: `e3_summary.py` takes the model; reading rule of spec section 6

**Files:** Modify `scripts/e3_summary.py`, `tests/test_e3_summary.py`.

**Interfaces — Consumes:** `e3_cells.cells`, `e3_cells.stem(..., model)`.

**Interfaces — Produces:**
- `FT_PAIRS = {"mmkg": [("depth", "no_depth", "+D")], "vrd": FT_MMSG_PAIRS, "vg": FT_MMSG_PAIRS}` with `FT_MMSG_PAIRS = [("depth_stats_only", "no_depth", "+Dstat - Control (section 3.2 rule 4)"), ("depth", "depth_stats_only", "depth vector, with depth statistics"), ("depth", "no_depth", "+D+Dstat - Control")]`; `pairs(model) -> dict` (`PAIRS` or `FT_PAIRS`).
- `GROUP_PAIR = {"geometry": ("fixed", "no_depth"), "feature_transe": ("depth", "no_depth")}` used by the image-group block (masked block stays GeometryMMKG-only in practice: FT has no `rr_mask` files).
- `read_baseline_c3(v: dict[str, dict[tuple[str, str], str]]) -> list[tuple[str, str]]` → `[stats_line, vector_line]`; stats status ∈ `"incomplete"`, `"C3 extends"` (both VRD sets `yes`), `"GeometryMMKG only"` (any `yes (negative)`), `"not refuted"`; vector status ∈ `"incomplete"`, `"vector helps"` (both `yes`), `"not refuted"`.
- `load_cell(root, cell, model="geometry")`: `rec.get("model", "geometry") != model` → `ValueError`; stem check via `e3_cells.stem(..., model=model)`.
- `summarize(..., n_boot=N_BOOT, model="geometry")`; `_claims(data, datasets, kinds, model="geometry")`: Feature-TransE → only the two `read_baseline_c3` lines, when a VRD dataset is in `datasets`; nothing for MMKG. CLI `--model {geometry,feature_transe}` (default geometry).

- [ ] **Step 1: Write the failing tests.**
  - `test_pairs`: existing asserts unchanged; `pairs("feature_transe")["mmkg"] == [("depth", "no_depth", "+D")]`; FT vrd and vg pair lists `[("depth_stats_only", "no_depth"), ("depth", "depth_stats_only"), ("depth", "no_depth")]`.
  - `test_read_baseline_c3`: with `S = ("depth_stats_only", "no_depth")`, `V = ("depth", "depth_stats_only")`: both sets `S: yes` → stats `"C3 extends"`; one `yes`, one `yes (negative)` → `"GeometryMMKG only"`; `equal` / `unclear` → `"not refuted"`; `yes` + `equal` → `"not refuted"`; `V: yes` on both → vector `"vector helps"`; `V: yes` + `equal` → `"not refuted"`; one set only → both `"incomplete"`.
  - `test_summarize_feature_transe_tiny`: `_write_cell` gains `model="geometry"` (prefix `feature-transe` and record key `model` for FT); cells `("no_depth", "depth")`, kind `mmkg`, `model="feature_transe"` → `d["pairs"]["depth - no_depth"]` exists, `d["groups"]` non-empty, `d["masked"] is None`, `"C2" not in md`.
  - `test_load_cell_refuses_other_model`: FT cell read with `model="geometry"` → `ValueError` mentioning `model`.
  - Every existing test passes unchanged.
- [ ] **Step 2:** `python tests/test_e3_summary.py` → FAIL.
- [ ] **Step 3: Implement.** Claim texts in English, one line each, naming both VRD verdicts (as `read_c3`). Module docstring: the FT pairs and rule, citing spec section 6.
- [ ] **Step 4:** `python tests/test_e3_summary.py` → pass.
- [ ] **Step 5: Commit** `scripts/e3_summary.py tests/test_e3_summary.py` — "E3 summary: Feature-TransE pairs and the pre-registered +Dstat reading rule".

### Task 5: `scripts/native_dstat.py` (NativE +Dstat table)

**Files:** Create `scripts/native_dstat.py`, `tests/test_native_dstat.py`.

**Interfaces — Consumes:** `core.data_engineering.fast_dataset.load_depth_stats`, `load_triples`, `read_count`.

**Interfaces — Produces:**
- `DSTAT_FILE = "ent_rgb_dstat_emb.pt"`, `RECORD_FILE = "dstat_table.json"`, `RTOL = 1e-6`.
- `build_dstat_table(data_dir: str) -> tuple[torch.Tensor, dict]`: `cat([ent_rgb_emb, z], 1)` float32, `z, info = load_depth_stats(<data_dir>/ent_depth_stats.pt, N, ent_img_mask, load_triples(data_dir, "train"))`; `info["path"]` reduced to the file name.
- `tensor_sha256(t: torch.Tensor) -> str`: sha256 of the contiguous float32 bytes.
- `reference(data_dir: str) -> dict`: `{"rgb_sha256", "depth_stats_sha256", "mu": [k], "sd": [k], "n_with_stats", "n_train_ref"}`; mu / sd in float64 from the raw `ent_depth_stats.pt` over the same rows as `load_depth_stats` (finite, with an image, in a train triple), sd with `ddof=1` clamped at 1e-6.
- `check_dstat_table(table, info, data_dir, expected: dict, rtol=RTOL) -> dict`: collects every failure, raises one `ValueError` listing them (names: `shape`, `finite`, `rgb columns`, `missing rows`, `rgb_sha256`, `depth_stats_sha256`, `n_with_stats`, `n_train_ref`, `mu`, `sd`, `z columns`); `z columns` = on rows with statistics, `table[:, d_rgb:]` within atol 1e-4 of `(x - mu) / sd` from `reference`. Returns the record `{"sha256": tensor_sha256(table), "shape": [N, D], "depth_stats": info, "reference": reference(data_dir)}`.
- `EXPECTED: dict[str, dict]` with the `Spatial-VRD-Trans` entry = `reference("data/Spatial-VRD-Trans")` computed on the laptop (Step 4).
- CLI: `python scripts/native_dstat.py --data data/Spatial-VRD-Trans` prints `reference` as JSON and the built table's shape and sha256.

- [ ] **Step 1: Write the failing tests** (tiny scene graph from `test_feature_transe._tiny_dataset(d, scene_graph=True)` named `Spatial-VRD-Trans`, plus `ent_depth_stats.pt` = seeded `randn(12, 9)`):
  - `test_build`: shape `[12, 17]`; `torch.equal(table[:, :8], rgb)`; `table[:, 8:]` equals `load_depth_stats(...)[0]`; rows 3 and 7 equal `cat([fill["rgb"], zeros(9)])`; `"/" not in info["path"]` and `"\\" not in info["path"]`; two builds give the same `tensor_sha256`.
  - `test_check_passes`: `check_dstat_table(t, info, d, reference(d))` returns a record with `sha256` of length 64; still passes with `mu` scaled by `1 + 1e-8`.
  - `test_check_fails`: each raises `ValueError` naming the check — `rgb_sha256` = `"0" * 64`; `n_train_ref` + 1; `mu[0]` scaled by `1 + 1e-3`; a missing-image row of the table changed by 1.0 (`missing rows`).
- [ ] **Step 2:** `python tests/test_native_dstat.py` → FAIL (no module).
- [ ] **Step 3: Implement** (docstring cites spec 5.5, the reason for the tolerance check).
- [ ] **Step 4:** run the CLI on `data/Spatial-VRD-Trans`; paste the printed reference into `EXPECTED["Spatial-VRD-Trans"]` (mu / sd as `repr` floats); `python -c` that `check_dstat_table(*build_dstat_table(d), d, EXPECTED["Spatial-VRD-Trans"])` passes on the laptop and the shape is `[N, 777]`. Then `python tests/test_native_dstat.py` → pass.
- [ ] **Step 5: Commit** `scripts/native_dstat.py tests/test_native_dstat.py` — "NativE +Dstat: build and check the RGB + depth statistics table".

### Task 6: `notebooks/native.py`: `dstat` in, `dconcat` out

**Files:** Modify `notebooks/native.py`.

**Interfaces — Consumes:** `native_dstat.build_dstat_table`, `check_dstat_table`, `EXPECTED`, `DSTAT_FILE`, `RECORD_FILE`.

- [ ] **Step 1:** Header markdown: title "Control / +D mean / +Dstat"; table rows `control`, `dmean`, `dstat` = NativE+Dstat (`ent_rgb_dstat_emb.pt`, 777, built in the notebook, Spatial-VRD-Trans only). Remove every `dconcat` (header, `SCENARIOS`, `_const`, metrics loop). `SCENARIOS` = `control`, `dmean`; `DSTAT_DATASETS = ("Spatial-VRD-Trans",)`.
- [ ] **Step 2:** Setup cell: on a `DSTAT_DATASETS` dataset also download `ent_depth_stats.pt`; after the existing checks, import `native_dstat` from `REPO_ROOT/scripts` (add `REPO_ROOT`, `sys` to the cell inputs), build, check against `EXPECTED[DATASET]`; pass → save the table to `DATA_DIR/DSTAT_FILE`, write the record to `DATA_DIR/RECORD_FILE`, link it as scenario `dstat`; fail → show the error in the cell output, no `dstat`. `RUN_NAMES` holds only the scenarios available.
- [ ] **Step 3:** Scenario UI: `options` and `value` = `list(RUN_NAMES)` (cell input `RUN_NAMES` instead of `SCENARIOS`). Train cell: for `dstat`, copy `DATA_DIR/RECORD_FILE` into `RESULTS_DIR` before the run and push with patterns `[f"*{_stem}*", RECORD_FILE]`. Metrics cell loops `("control", "dmean", "dstat")`.
- [ ] **Step 4: Verify:** `python -m py_compile notebooks/native.py`; `python -m marimo check notebooks/native.py` if the installed marimo has `check`; `grep -n dconcat notebooks/native.py` → nothing.
- [ ] **Step 5: Commit** `notebooks/native.py` — "NativE notebook: dstat scenario on Spatial-VRD-Trans, drop dconcat".

### Task 7: `notebooks/geometry.py`: model choice in Tune and E3

**Files:** Modify `notebooks/geometry.py` (new cell before the Tune UI cell; Tune UI, Tune run, tune table, E3 UI, E3 run, E3 table cells).

**Interfaces — Consumes:** `model_runs.results_dir`, `model_runs.tune_point`, `e3_cells.cells`, `e3_cells.resolve(..., model)`, `e3_cells.stem(..., model)`, `e3_cells.e3_root`, `e3_summary.summarize(..., model)`.

- [ ] **Step 1:** New cell: `model_ui` (radio "GeometryMMKG" → `geometry`, "Feature-TransE" → `feature_transe`, default GeometryMMKG), markdown: the choice applies to Tune, the tune table, E3 and the E3 table only; train / E1 / E2 / E2b cells are GeometryMMKG. Return `MODEL = model_ui.value`.
- [ ] **Step 2:** Tune UI: for Feature-TransE the multiselect options and value are `e3_cells.cells("feature_transe")[DATASET]`; GeometryMMKG branch unchanged; header names the model and the folder `<results_dir(MODEL, "tune")>/<dataset>/...`.
- [ ] **Step 3:** Tune run: `_prefix = f"{results_dir(MODEL, 'tune')}/{DATASET}"`; `_run_point` takes `p = tune_point(MODEL, DATASET, DATA_DIR, _v, _lr, _do, WORK_DIR, _epochs)` and uses `p["stem"]`, `p["out"]`, `p["args"]`, `p["hf_subdir"]` (the literal `_tag` line and the `geometry_` stem go); the edge-mode `snapshot_download` pattern and the local root use `_prefix` / `results_dir`. Tune table cell: same root by model.
- [ ] **Step 4:** E3 UI: cells from `e3c.cells(MODEL)`, header names the model and `e3_root(MODEL)`. E3 run: snapshot patterns from `results_dir(MODEL, "tune")` and `e3_root(MODEL)` (E2 / E2b patterns only for GeometryMMKG); `e3c.resolve(_hf, DATASET, _cell, model=MODEL)`; `_sub = f"{e3c.e3_root(MODEL)}/{DATASET}/{_cell}"`; every `e3c.stem(...)` gets `model=MODEL`. E3 table: root `e3_root(MODEL)`, `summarize(..., model=MODEL)`.
- [ ] **Step 5: Verify:** `python -m py_compile notebooks/geometry.py`; `python -m marimo check notebooks/geometry.py` if available; `grep -n "inorm-ddrop0.3-tproj" notebooks/geometry.py` shows no hit in the Tune run cell; `python tests/test_model_runs.py` (pins the GeometryMMKG strings the cell now gets from `tune_point`).
- [ ] **Step 6: Commit** `notebooks/geometry.py` — "geometry notebook: Feature-TransE in the Tune and E3 cells".

### Task 8: RESEARCH_PLAN and the full test run

**Files:** Modify `RESEARCH_PLAN.md` (only the passages below).

- [ ] **Step 1:** Write, in Vietnamese and the file's style (spec section 8): 3.2 point 4 = the reading rule of spec section 6; P3.1 = `depth_stats_only` coded, Feature-TransE in the Tune and E3 cells (drop "Còn làm"), paper names of spec 5.6; P3 naming table row 7 = Feature-TransE / +D / +D+Dstat / +Dstat; P3.0d = `native.py` scenarios `control` / `dmean` / `dstat` (`dstat` Spatial-VRD-Trans only), `dconcat` removed; P4.0 = Feature-TransE on MMSG about 25 GPU hours for the three variants (instead of 7–9), run order of spec 5.7.
- [ ] **Step 2: Full test run:** `for f in tests/test_*.py; do python "$f" || echo "FAIL $f"; done` → no `FAIL` line (`test_momok_patch.py` prints "skipped" without `MOMOK_DIR`).
- [ ] **Step 3: Commit** only this plan's hunks of `RESEARCH_PLAN.md` (`git add -p` if the file holds other sessions' edits) — "RESEARCH_PLAN: baseline +Dstat code, reading rule, Feature-TransE budget".

## After the code (user runs on Molab)

1. `geometry.py`, Spatial-VRD-Trans, Feature-TransE: Tune (base grid, then edge mode) for the three variants; read `total_sec` of the first point and update P4.0.
2. E3 cell with Feature-TransE on Spatial-VRD-Trans (seed 42 gate, then 43, 44); E3 table.
3. The same on Spatial-VRD, then Spatial-VG (1 seed).
4. NativE `dstat`: when NativE has its tune machine (another session).
