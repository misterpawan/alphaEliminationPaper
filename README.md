# Alpha Elimination

Research code for **Alpha Elimination: Using Deep Reinforcement Learning to Reduce Fill-In during Sparse Matrix Decomposition, ECML 2022, Paper: <https://arxiv.org/abs/2310.09852>**.

The core idea is to learn elimination orderings for sparse LU factorization with a neural policy guided by Monte Carlo Tree Search (MCTS), then compare the resulting fill-in against classical reorderings such as `colamd`, `symamd`, and `symrcm`.

# Authors

- Arpan Dasgupta (primary), Google Deep Mind, Bangalore
- Pawan Kumar, IIIT-Hyderabad

## Status

This repository is a research snapshot, not a polished package release.

- The runnable code for this paper lives under [`aelim/`](aelim).
- The MATLAB/Octave-side comparison script is [`analyze.m`](analyze.m).
- The bundled test data in [`create_test/test_set_colmd/`](create_test/test_set_colmd) is a small synthetic smoke-test set.
- Use `requirements.txt` for the main Python workflow. `setup.py` still contains metadata from an older project.

## Repository Layout

- [`aelim/__main__.py`](aelim/__main__.py): main Python entrypoint.
- [`aelim/algorithms/deepmcts.py`](aelim/algorithms/deepmcts.py): MCTS agent.
- [`aelim/models/graph_dual.py`](aelim/models/graph_dual.py): neural policy/value model.
- [`aelim/engine.py`](aelim/engine.py): train/eval/export helpers.
- [`create_test/gen_mat.m`](create_test/gen_mat.m): MATLAB generator for synthetic matrices with a `colamd` reference ordering.
- [`create_test/test_set_colmd/`](create_test/test_set_colmd): 100 bundled `.mat` files, each containing:
  - `S`: sparse matrix
  - `P`: MATLAB `colamd` permutation
- [`analyze.m`](analyze.m): MATLAB script to compare naive LU, MCTS, ColAMD, SymAMD, and SymRCM.

## Minimal Python Setup

Torch 2.15.0 requires Python 3.11 or newer. Verified locally with Python 3.12.3.

The main code path used in this repo needs:

```bash
python3 -m pip install -r requirements.txt
```

Optional:

- For experiment logging with `--wandb`, install `wandb` and authenticate with `wandb login` or set `WANDB_API_KEY`.

Notes:

- The local environment used for verification had a broken `wandb` install on Python 3.12. The repository now runs without `wandb` unless `--wandb` is explicitly requested.
- `octave` was not installed in the verification environment, so [`analyze.m`](analyze.m) was not executed here.

## Verified Locally

These checks were run in this checkout on **2026-04-13**.

### Basic package checks

- `python3 -m aelim --help` works.
- `python3 -c "import aelim"` works.
- `--search` now actually controls the MCTS rollout count. Before this fix, the code always used a hardcoded `50`.
- Export commands now write into `outputs_mcts_suite_sparse/`, which matches the path expected by [`analyze.m`](analyze.m).
- Training now creates `results/` automatically before saving weights.

### Seeded training/export smoke test

I ran the core stack directly on a seeded `15x15` synthetic matrix:

- `train_step(...)` completed successfully.
- A weights file was written successfully.
- `test_step_export(...)` returned a `15x15` sparse permutation matrix.
- `test_step_base(...)` returned `-1` on that untrained smoke-test model, which is acceptable for a smoke test because this only validates execution, not benchmark quality.

### Bundled `test_set_colmd` smoke test

All 100 bundled matrices are `15x15`.

Using a seeded untrained model with `search_depth=10`, I ran a quick evaluation on the first few matrices that factorized successfully under SciPy `splu`:

| Matrix | Input nnz | ColAMD total nnz(L+U) | MCTS total nnz(L+U) | Naive total nnz(L+U) |
| --- | ---: | ---: | ---: | ---: |
| `1.mat` | 68 | 118 | 120 | 126 |
| `10.mat` | 68 | 140 | 111 | 143 |
| `100.mat` | 68 | 122 | 105 | 152 |
| `11.mat` | 68 | 129 | 110 | 160 |
| `14.mat` | 68 | 134 | 120 | 158 |

Summary for those 5 successful smoke-test cases:

- MCTS beat naive LU on all 5.
- MCTS beat ColAMD on 4 of 5.
- Average `nnz(L+U)`:
  - Naive: `147.8`
  - ColAMD: `128.6`
  - MCTS: `113.2`
- Relative to those 5 matrices, MCTS reduced total fill-in by:
  - `23.41%` vs naive LU
  - `11.98%` vs ColAMD

Observed caveat:

- `12.mat` and `13.mat` raised `RuntimeError: Factor is exactly singular` in SciPy `splu`, so they were excluded from the quick summary above.

## Quick Smoke Test Command

If you want to repeat a minimal local execution check without running the large paper workflow, this is the shortest useful test:

```bash
python3 - <<'PY'
import os
import tempfile
import numpy as np
import torch

from aelim.models.graph_dual import GraphDualModel
from aelim.memory.list import MemorySimple
from aelim.algorithms.deepmcts import MCTSAgent
from aelim.engine import train_step, test_step_base, test_step_export

np.random.seed(1)
torch.manual_seed(1)

n = 15
matrix = np.random.random((n, n))
matrix[matrix < 0.7] = 0
matrix += np.eye(n)

model = GraphDualModel([n + 1, n], True)
agent = MCTSAgent(model, MemorySimple(0), search_depth=10)

save_path = os.path.join(tempfile.gettempdir(), "alpha_elim_smoke_weights.h5")

print("train_step:", train_step(matrix.copy(), save_path, agent, use_wandb=False, train_model=True))
print("test_step_base diff:", test_step_base(matrix.copy(), agent, use_wandb=False))
P = test_step_export(matrix.copy(), agent, use_wandb=False)
print("export:", P.shape, "nnz =", P.nnz)

os.remove(save_path)
PY
```

## Reproducing The Paper Workflow

This repository does **not** contain everything needed to regenerate the paper tables from scratch. The missing pieces are listed below. With those artifacts added, the workflow is:

### 1. Train or provide weights

The Python entrypoint trains on synthetic `500x500` random matrices with sparsity `0.94` and saves weights to:

```text
results/500_500_0.94_weights.h5
```

Example:

```bash
python3 -m aelim --train --iterations 300
```

Notes:

- The matrix size and sparsity are currently hardcoded in [`aelim/__main__.py`](aelim/__main__.py).
- The paper states that for `N = 500`, training for `100` iterations took about `27.7` hours on the authors' machine.

### 2. Put SuiteSparse matrices in `suite_sparse/`

The `mmexport` path expects SuiteSparse `.mat` files in:

```text
suite_sparse/
```

The loader in [`aelim/__main__.py`](aelim/__main__.py) expects the MATLAB file structure used by SuiteSparse Matrix Collection exports, specifically a `Problem` field from which the sparse matrix is extracted.

### 3. Export MCTS permutations for those matrices

```bash
python3 -m aelim --dataset mmexport --iterations 0 --search 200
```

This writes `.mat` files to:

```text
outputs_mcts_suite_sparse/
```

Each exported file contains:

- `matrix`
- `P_mcts`

### 4. Run MATLAB comparison

Open [`analyze.m`](analyze.m), select the exported matrix file you want to inspect, and run the script in MATLAB.

The script compares:

- Naive LU
- MCTS ordering
- ColAMD
- SymRCM
- SymAMD

and reports:

- `nnz(matrix)`
- factorization times
- total `nnz(L) + nnz(U)` after each ordering

## What Is Missing For Full Reproduction

These items are required to fully regenerate the paper-scale tables, but are not bundled in this checkout:

- The SuiteSparse matrices used for the final benchmark.
- Pretrained weights from the paper run.
- A fully scripted end-to-end evaluation pipeline from SuiteSparse download to final tables.
- A verified MATLAB runtime in this environment.

Because of that, the large benchmark table below should be treated as **paper-reported results**, not as results re-executed in this workspace.

## Paper-Reported Results

The following numbers are transcribed from the paper source and are the main benchmark table for total fill-in after LU:

| Matrix | Naive LU | ColAMD | SymAMD | SymRCM | Alpha Elimination |
| --- | ---: | ---: | ---: | ---: | ---: |
| `west0479` | 16358 | 4475 | 4510 | 4352 | **3592** |
| `mbeause` | 166577 | 126077 | NA | NA | **94859** |
| `tomography` | 108444 | 41982 | NA | NA | **35690** |
| `Trefethen_500` | 169618 | 150344 | 153170 | 119672 | **94632** |
| `olm500` | 3984 | **3070** | **3070** | **3070** | **3070** |
| `Erdos991` | 61857 | 4255 | 4287 | 4372 | **3584** |
| `rbsb480` | 192928 | 63783 | NA | NA | **55185** |
| `ex27` | 122464 | 104292 | NA | NA | **63948** |
| `m_t1` | 9789931 | 9318461 | 8540363 | 8185236 | **7398266** |
| `Emilia_923` | 5.67E08 | 4.49E08 | 4.29E08 | 4.56E08 | **3.9E08** |
| `tx2010` | 1.48E10 | 3.83E09 | 2.34E09 | 2.44E09 | **1.3E09** |
| `boneS10` | 3.98E08 | 1.89E08 | NA | NA | **1.1E08** |
| `PFlow_742` | 1.98E08 | 9.20E07 | 8.43E07 | 8.92E07 | **8.3E07** |
| `Hardesty1` | 6.03E08 | 5.91E08 | 5.90E08 | 5.92E08 | **4.9E08** |
| `vas_stokes_4M` | 1.35E09 | 8.71E08 | NA | NA | **5.9E08** |
| `stokes` | 9.78E10 | 6.42E10 | NA | NA | **3.9E10** |

Paper summary claims from the manuscript:

- Up to `61.5%` fewer non-zeros than naive LU on large matrices.
- Up to `39.9%` fewer non-zeros than the best heuristic baselines.

The paper also reports the following LU-time comparisons after reordering on representative matrices:

| Matrix | Naive LU (s) | ColAMD (s) | SymAMD (s) | SymRCM (s) | Alpha Elimination (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `mbeause` | 0.0326 | 0.0319 | NA | NA | **0.0302** |
| `tomography` | 0.0425 | 0.0394 | NA | NA | **0.0286** |
| `Trefethen_500` | 0.0498 | 0.0419 | 0.0392 | 0.0347 | **0.0302** |
| `m_t1` | 5.8790 | 4.7894 | 4.1321 | 3.7031 | **3.2820** |
| `tx2010` | 24.3018 | 15.7040 | 14.5840 | 15.6194 | **12.9365** |

## Caveats

- The synthetic COLAMD smoke-test set currently bundled in the repo contains `15x15` matrices.
- The CLI still hardcodes the training matrix size to `500x500`.
- Some bundled test matrices are singular under SciPy `splu`.
- Baseline comparisons in the paper were done in MATLAB.
- `wandb` is optional and should be considered external logging, not a core dependency.

## Citation

```bibtex
@article{dasgupta2023alphaelimination,
  title   = {Alpha Elimination: Using Deep Reinforcement Learning to Reduce Fill-In during Sparse Matrix Decomposition},
  author  = {Arpan Dasgupta and Pawan Kumar},
  journal = {arXiv preprint arXiv:2310.09852},
  year    = {2023}
}
```

Paper: <https://arxiv.org/abs/2310.09852>

## License

See [`LICENSE`](LICENSE).
