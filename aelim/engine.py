from time import perf_counter

import numpy as np
import torch
from scipy.sparse.linalg import splu
from scipy.sparse import csc_matrix

from .metas import CombinerAgent
from .environment.env import step
from .environment.state import MatrixState


def train_step(matrix, save_path, agent=CombinerAgent, *, train_model=True):
    state = MatrixState(matrix)

    for _ in range(1, min(state.dimensions)):
        action = agent.act(state)
        state, _, done, _ = step(action, state)

        if done:
            if train_model:
                agent.replay()
                torch.save(agent.model.state_dict(), save_path)
            return True

    print("Did not work!!")
    return False


def test_step_base(matrix, agent=CombinerAgent):
    """Compare the policy with choosing the first available pivot."""
    naive = MatrixState(matrix.copy())
    state = MatrixState(matrix)
    for _ in range(1, min(state.dimensions)):
        state, _, done, _ = step(agent.act_test(state), state)
        # argmax takes the first True entry, including the empty-column fallback.
        naive, _, _, _ = step(naive.get_action_mask(), naive)
        if done:
            break

    return np.count_nonzero(naive.matrix) - np.count_nonzero(state.matrix)


def _pivot_order(matrix, agent):
    """Track row indices while the agent eliminates successive columns."""
    state = MatrixState(matrix)
    order = np.arange(matrix.shape[0])
    for row in range(min(matrix.shape) - 1):
        action = agent.act(state)
        state, _, done, _ = step(action, state)
        pivot = np.argmax(action)
        order[[row, pivot]] = order[[pivot, row]]
        if done:
            break
    return order, state


def factorize(matrix, *, mcts=False):
    """Keep the supplied column order and use the original MCTS pivot settings."""
    options = dict(diag_pivot_thresh=0, options={"SymmetricMode": True}) if mcts else {}
    return splu(csc_matrix(matrix), permc_spec="NATURAL", **options)


def test_step_colmd(matrix, P, agent=CombinerAgent):
    start = perf_counter()
    order, state = _pivot_order(matrix, agent)
    print(f"Time taken: {perf_counter() - start:.6f} s")

    for name, factors in (
        ("ColAMD", factorize(matrix @ P)),
        ("MCTS", factorize(matrix[order], mcts=True)),
        ("Naive", factorize(matrix)),
    ):
        left, right = factors.L.count_nonzero(), factors.U.count_nonzero()
        print(name, "-", left, right, left + right)

    return np.count_nonzero(matrix) > np.count_nonzero(state.matrix)


def test_step_export(matrix, agent=CombinerAgent):
    """Return a sparse permutation P such that P @ matrix follows the search order."""
    order, _ = _pivot_order(matrix, agent)
    n = len(order)
    return csc_matrix((np.ones(n), (np.arange(n), order)), shape=(n, n))
