# Alpha Elimination

**Using deep reinforcement learning to reduce fill-in during sparse matrix decomposition**

Arpan Dasgupta (Google DeepMind, Bangalore) · Pawan Kumar (IIIT Hyderabad) · ECML 2022

[Paper](https://arxiv.org/abs/2310.09852) · [Run the experiment](#reproduce-the-bundled-results) · [Paper benchmarks](docs/paper-results.md) · [MIT license](LICENSE)

When sparse LU factorization turns a zero into a nonzero, the factors can take more space to store and more work to compute. Choosing a different pivot row can prevent some of this **fill-in**. Alpha Elimination uses a neural network to guide Monte Carlo Tree Search (MCTS) over the available pivot rows.

![LU factor patterns for 11.mat. Naive LU creates 77 new positions and the MCTS ordering creates 27.](docs/fill-in.gif)

On [11.mat](create_test/test_set_colmd/11.mat), both orderings start with the same 68 nonzeros. Each panel shows the rows in their final pivot order. Orange marks new positions as each pivot row and column of the factors is revealed. MCTS gives **50 fewer fill positions** on this example.

## Reproduce the bundled results

From the repository root, use Python 3.11 or newer. The checks run on CPU with the included matrices and initialize their own weights.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The [tests](tests/test_reproduction.py) train on one synthetic matrix, reload the checkpoint, then check evaluation and permutation export. A separate experiment uses an **untrained model** with NumPy and PyTorch seeded at 0, ten MCTS simulations per move, and filenames in lexicographic order. It checks all 100 permutations. Twelve matrices are structurally singular, leaving 88 for the LU comparison.

| Ordering | Mean nonzeros in L and U | Cases with fewer nonzeros using MCTS |
| --- | ---: | ---: |
| Naive LU | 151.13 | 88 of 88 |
| MATLAB ColAMD permutation | 131.60 | 76 of 88 |
| MCTS | **116.94** | — |

The metric is `nnz(L) + nnz(U)`, so the diagonal counts twice. For the animation above, naive LU gives 68 + 77 + 15 = 160 and MCTS gives 68 + 27 + 15 = 110.

<details>
<summary>First five nonsingular cases and numerical settings</summary>

| Matrix | Naive LU | ColAMD | MCTS |
| --- | ---: | ---: | ---: |
| 1.mat | 126 | **118** | 120 |
| 10.mat | 143 | 140 | **111** |
| 100.mat | 152 | 122 | **105** |
| 11.mat | 160 | 129 | **110** |
| 14.mat | 158 | 134 | **120** |

The [bundled files](create_test/test_set_colmd) contain a 15 × 15 sparse matrix `S` and a one-based column permutation `P`. The [MATLAB generator](create_test/gen_mat.m) currently creates a separate 50 × 50 dataset.

SciPy SuperLU keeps the supplied column order for all three methods. The MCTS run also uses `diag_pivot_thresh=0` and `SymmetricMode=True`, so the comparisons reflect both ordering and pivot settings. The reference run used Python 3.12.3, NumPy 2.5.5, SciPy 1.18.1 and PyTorch 2.15.0 on one CPU thread. Different numerical libraries can change pivot choices.

</details>

## How the search works

1. [Encode the matrix](aelim/environment/state.py) as a binary nonzero pattern with an extra row identifying the active column.
2. [Predict](aelim/models/graph_dual.py) a distribution over pivot rows and a value for the current state.
3. [Search](aelim/algorithms/deepmcts.py) candidate rows, using the change in nonzero count as the immediate reward.
4. [Apply the pivot](aelim/environment/env.py) and advance one column. The [exporter](aelim/engine.py) records the row order as a sparse permutation matrix.

## Run the 500 × 500 workflow

The [command-line program](aelim/__main__.py) uses a fixed model size. Run `python -m aelim --help` for options. Use the small tests above for a quick check.

```bash
# Train on synthetic matrices, then evaluate the policy
python -m aelim --train --iterations 300 --seed 0

# Export permutations for local SuiteSparse inputs
python -m aelim --dataset mmexport --iterations 0 --search 200 --seed 0
```

Training saves weights to `results/500_500_0.94_weights.h5`. The program loads that file when present and otherwise starts from random weights. The original code uses opposite thresholds for the random matrices. Training retains roughly 94% of entries and synthetic evaluation retains roughly 6%.

| Dataset | Behavior after the synthetic iterations |
| --- | --- |
| `base` | Compare the policy with the first available pivot on 100 synthetic matrices. |
| `colmd` | Pad the bundled matrices to 500 × 500 and compare orderings on nonsingular inputs. |
| `export` | Export permutations for 100 random symmetric matrices. |
| `mmexport` | Read sparse square matrices of order at most 500 from `suite_sparse/*.mat` using the MATLAB field `Problem.A`. |

Both export modes write `matrix` and `P_mcts` to `outputs_mcts_suite_sparse/`. Select an exported file in [analyze.m](analyze.m) and run it in MATLAB to compare LU counts and timings.

> **Scope of reproduction**
> The [published results](docs/paper-results.md) use separate SuiteSparse inputs and trained weights that are absent from this checkout. The fixed-size CLI cannot directly process the larger paper matrices. The CPU tests above cover the bundled data. They do not reproduce the full MATLAB benchmarks.

## Citation

```bibtex
@article{dasgupta2023alphaelimination,
  title   = {Alpha Elimination: Using Deep Reinforcement Learning to Reduce Fill-In during Sparse Matrix Decomposition},
  author  = {Arpan Dasgupta and Pawan Kumar},
  journal = {arXiv preprint arXiv:2310.09852},
  year    = {2023}
}
```
