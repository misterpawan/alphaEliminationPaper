import copy

import numpy as np

from ..environment.state import MatrixState
from ..hyperparams import REWARD_NON_ZEROS, REWARD_WRONG_MOVE


def step(action, input_state: MatrixState, eval=False):
    """Eliminate one column using the highest-scoring row as the pivot.

    Return a new state, reward, completion flag and diagnostic message.
    """
    state: MatrixState = copy.deepcopy(input_state)
    swap_pos = np.argmax(action)
    cur_elim_pos = state.elim_row
    if swap_pos < cur_elim_pos:
        state.done = True
        return state, REWARD_WRONG_MOVE, 1, "Selected row before elim"
    if swap_pos != cur_elim_pos and state.matrix[swap_pos, cur_elim_pos] == 0:
        state.done = True
        return state, REWARD_WRONG_MOVE, 1, "Selected row before elim"
    state.execute_elimination(swap_pos)
    nonzeros_created = np.count_nonzero(
        input_state.matrix) - np.count_nonzero(state.matrix)
    reward = nonzeros_created * REWARD_NON_ZEROS
    done = state.is_done()
    debugging_output = f"Performed Gaussian Elim after swapping row {cur_elim_pos} for row {swap_pos}"
    return state, reward, done, debugging_output


def evaluate(action, input_state: MatrixState):
    """Return the reward for a candidate pivot without changing the input state."""
    _next_state, reward, _done, _debug = step(action, input_state, eval=True)
    return reward
