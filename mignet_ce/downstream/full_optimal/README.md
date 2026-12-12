# Full Optimal

Run the existing Formal Two-stage method from two H5AD inputs or a batch of experiments. The workflow writes its own prepared inputs, checkpoints, metrics and optional plots under the chosen output root.

## Quick start

~~~powershell
python -u -m mignet_ce.downstream.full_optimal --h5ad-t data/t1.h5ad --h5ad-tp data/t2.h5ad --times 11.5 12.5 --species mouse --output-root output/full_optimal/single
python -u -m mignet_ce.downstream.full_optimal --batch-config configs/full_optimal/example_batch.json --output-root output/full_optimal/batch --devices cuda:0
python -m mignet_ce.downstream.full_optimal.render --results-root output/full_optimal/batch --visualization default
~~~

The main Full Optimal command defaults to `configs/full_optimal/prototype_unified.json`. It uses initial K=100, maximum budgets of 4000 epochs per stage, independent early stopping and shift-invert HKS. Stage 2 checks that at least 80% of the last 200 epochs qualify for strict checkpoint selection and checks the ΔEI and CQ window medians. The method uses alpha CCI 0.2, KNN 30, the `all_features` local graph, two local dimensions and seed 42. Batch settings override defaults, and explicit CLI options override batch settings. For inputs smaller than K=100, set a legal `--prototype-k` or specify it in the batch. The dry run checks K against both input sizes.

Use `--training-profile legacy` to reproduce the historical K=40 default, 1500-epoch budget and 45/55 split. The sensitivity, Prototype and paper study commands use their experiment configurations. The scheduler defaults to the first visible GPU, resumes completed tasks and continues after a failure. Unified training writes the Stage 1 and Stage 2 diagnostics to `results/prototype.csv`, `results/convergence.csv` and `figures/convergence/`.

## Inputs and network reuse

Each H5AD supplies X, unique observation and gene names, N × 2 spatial coordinates in obsm["spatial"] and raw counts in layers["count"] or layers["counts"]. Explicit counts_source values include count, counts, X and raw.X. A processed declaration requires a compatible stage and GRN generation still requires confirmed counts.

Each Batch JSON experiment supplies dataset_id, species, samples and explicit ordered pairs. Optional keys include organ, input_scale, prototype_k and seeds. Sample paths in a batch are relative to the JSON file. CLI paths are relative to the working directory. The bundled example uses the repository's local mouse heart layout.

Specify external CCI with matrix and index, and GRN with edges, vim and summary. The lookup order is explicit files, an explicit network root or a standard Data Factory directory, and an already-validated generated result. Missing networks are generated independently. Incomplete and ambiguous bundles produce errors. Use --no-network-discovery to test generation starting from H5AD alone. COMMOT generation needs the existing package or source checkout and species LR resources. GENIE3 uses a species-specific TF list if available through auto, or selected genes where the legacy fallback applies. Reused networks do not require the generation dependencies.

The workflow computes developmental features jointly for all listed samples, including reference time points absent from pairs. It saves one CSV per time point and uses the existing maturity CSV loader. For Seurat domains, provide the corresponding Spot H5AD and membership table (spot_h5ad and spot_domain_map) or use the standard Data Factory layout. Declare maturity for every trained time point to read the same files as Formal Core's existing mode. Preserve archived CCI, GRN and maturity files when reproducing a historical experiment. Custom non-Spot scales can use aligned external maturity CSVs.

## Operations and validation

- Use --dry-run to validate H5ADs and discovered external networks and print the task plan without writing outputs.
- --stage prepare prepares networks, maturity and pair inputs. --stage train consumes completed preparation from the same root. Run --stage collect --output-root PATH to refresh reports from saved artifacts. By default all stages run, and --visualization default adds plotting.
- --devices cpu is available for local smoke tests. For GPU work use --devices cuda:0 or select multiple visible devices. The default dispatch threshold is 18 GiB. Devices below the configured capacity get a lower effective threshold recorded in the scheduler log. A genuine CUDA OOM gets one exclusive retry.
- A shared CPU budget covers preparation, generation and training. --no-resume creates a separate attempt. Failed or corrupt task directories are preserved when retrying.
- A successful run produces results/metrics.csv, task_status.csv, execution.json and per-task artifacts. The metrics include the formal assignment-induced CQ and Direct JS from the trained macro PIJ.
- Feature preparation uses `--feature-seed` and training uses `--seed`. Identical pair preparation is shared across training seeds and epoch budgets. `--deterministic` is enabled by default. Each run records prepared-input fingerprints and the actual torch/CUDA settings in `run/reproducibility.json`. `--devices auto` dispatches jobs across all visible GPUs.
- The regression JSON uses four samples and trains only 11.5 → 12.5. To compare against the historical run, set maturity on both trained samples to the same historical CSVs used by the legacy run. For the automatic maturity comparison, omit those paths and compare the four-stage CSVs against the existing builder. Use just the two samples and --no-network-discovery for the separate H5AD-only test.
- Run the test suite via python -m pytest mignet_ce/downstream/full_optimal/tests. The audit command takes two trained artifact directories.

~~~powershell
python -m mignet_ce.downstream.full_optimal.audit --legacy output/legacy/run --new output/full_optimal/optimal_runs/example/run
~~~

A single GPU supports the scientific regression and real single-device scheduling. Test two-device dispatch logic with the scheduler unit tests and measure simultaneous execution and throughput on a dual-GPU machine.

## Task 1 and Task 2 on the server

Run each command from the server project directory. Run the Task 1 check first and read `output/full_optimal_task1/results/determinism.json`. A complete comparison succeeds when it reports `identical` for the three repeats.

```bash
python -B -u -m mignet_ce.downstream.full_optimal.sensitivity --experiment determinism --batch-config configs/full_optimal/sensitivity.json --data-base '/home/jovyan/public/datasets' --dataset mouse_heart --output-root output/full_optimal_task1 --devices cuda:0 --repeats 3 --epochs 1500
```

Check the Task 2 inputs and its 20 planned training jobs.

```bash
python -B -u -m mignet_ce.downstream.full_optimal.sensitivity --experiment epochs --batch-config configs/full_optimal/sensitivity.json --data-base '/home/jovyan/public/datasets' --output-root output/full_optimal_task2 --devices auto --dry-run
```

Run all four Spot datasets at K=40 and 1,500, 2,000, 3,000, 4,000 and 5,000 epochs with a 45/55 stage split. Each task has its own run folder. Reissue the command to reuse completed jobs.

```bash
python -B -u -m mignet_ce.downstream.full_optimal.sensitivity --experiment epochs --batch-config configs/full_optimal/sensitivity.json --data-base '/home/jovyan/public/datasets' --output-root output/full_optimal_task2 --devices auto
```

`run/metrics.csv` holds all epochs. `run/train.log` includes weighted loss terms at the configured logging interval. The PNG and PDF reports under `figures/convergence/` mark the two training stages and the selected checkpoints. `results/convergence.csv` records the last 10% of each stage, including its range, fluctuation and checkpoint values. To regenerate reports from the completed artifacts, run the collect stage.

```bash
python -B -u -m mignet_ce.downstream.full_optimal.sensitivity --experiment epochs --stage collect --output-root output/full_optimal_task2
```
