import argparse
from pathlib import Path

import numpy as np
import scipy.io as sio
from scipy.sparse import csc_matrix
from scipy.sparse.csgraph import structural_rank
import torch
from tqdm import tqdm

from .algorithms.deepmcts import MCTSAgent
from .engine import test_step_colmd, test_step_base, test_step_export, train_step
from .memory.list import MemorySimple
from .models.graph_dual import GraphDualModel


def pad_matrix(matrix, size):
    """Keep smaller matrices in the bottom-right block of the model input."""
    rows, cols = matrix.shape
    if rows != cols or rows > size:
        raise ValueError(f"Expected a square matrix of order at most {size}, got {matrix.shape}")
    if rows == size:
        return matrix
    padded = np.eye(size)
    padded[-rows:, -cols:] = matrix
    return padded


def export_matrix(path, matrix, agent):
    permutation = test_step_export(matrix, agent)
    sio.savemat(path, {"matrix": csc_matrix(matrix), "P_mcts": permutation})
    print(f"Saved {path} ({np.count_nonzero(matrix)} nonzeros)")
    agent.memory.clear()


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate sparse matrix pivot orderings.")
    parser.add_argument("--dataset", default="base", choices=("base", "colmd", "export", "mmexport"))
    parser.add_argument("--iterations", default=100, type=int,
                        help="Synthetic iterations before evaluation. Set to 0 for evaluation only.")
    parser.add_argument("--train", action="store_true", help="Update and save the model.")
    parser.add_argument("--search", default=200, type=int, help="MCTS simulations per move.")
    parser.add_argument("--seed", type=int, help="Seed NumPy and PyTorch for repeatable runs.")
    args = parser.parse_args()
    if args.search < 1 or args.iterations < 0:
        parser.error("--search must be positive and --iterations must be nonnegative")
    if args.seed is not None:
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)

    n = 500
    threshold = 0.94
    test_iters = 100
    model = GraphDualModel([n + 1, n], True)
    agent = MCTSAgent(model, MemorySimple(0), search_depth=args.search)
    save_path = Path("results") / f"{n}_{n}_{threshold}_weights.h5"
    if save_path.exists():
        model.load_state_dict(torch.load(save_path, weights_only=True))
    if args.train:
        save_path.parent.mkdir(exist_ok=True)

    for _ in tqdm(range(args.iterations)):
        matrix = np.random.random((n, n))
        # Preserve the original training and evaluation thresholds.
        matrix[matrix > threshold] = 0
        train_step(matrix, save_path, agent, train_model=args.train)
        agent.memory.clear()

    if args.dataset == "base":
        count = 0
        for _ in range(test_iters):
            matrix = np.random.random((n, n))
            matrix[matrix < threshold] = 0
            diff = test_step_base(matrix, agent)
            print("Test difference (higher is better)", diff)
            count += int(diff >= 0)
        print(f"Matched or improved in {count}/{test_iters}")
    elif args.dataset == "colmd":
        for path in sorted(Path("create_test/test_set_colmd").glob("*.mat")):
            data = sio.loadmat(path, spmatrix=True)
            if structural_rank(data["S"]) < data["S"].shape[0]:
                print(f"Skipping structurally singular matrix {path.name}")
                continue
            matrix = pad_matrix(data["S"].toarray(), n)
            columns = data["P"].ravel().astype(int) - 1
            permutation = pad_matrix(np.eye(len(columns))[:, columns], n)
            print(path.name)
            test_step_colmd(matrix, permutation, agent)
            agent.memory.clear()
    else:
        output = Path("outputs_mcts_suite_sparse")
        output.mkdir(exist_ok=True)
        if args.dataset == "export":
            for i in range(test_iters):
                matrix = np.random.random((n, n))
                matrix[matrix < threshold] = 0
                lower = np.tril_indices(n, -1)
                matrix[lower] = matrix.T[lower]
                export_matrix(output / f"{i}.mat", matrix, agent)
        else:
            paths = sorted(Path("suite_sparse").glob("*.mat"))
            if not paths:
                parser.error("Place SuiteSparse .mat files in suite_sparse/ before running mmexport")
            for path in paths:
                problem = sio.loadmat(path, spmatrix=True)["Problem"][0, 0]
                matrix = pad_matrix(problem["A"].toarray(), n)
                export_matrix(output / path.name, matrix, agent)


if __name__ == "__main__":
    main()
