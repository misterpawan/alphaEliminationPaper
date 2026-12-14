import numpy as np
import torch

from copy import deepcopy


class MatrixState:
    """Matrix and current pivot row during Gaussian elimination."""

    def __init__(self, matrix, row=0):
        self.matrix = matrix
        self.dimensions = matrix.shape
        self.elim_row = row
        self.done = False

    def execute_elimination(self, index):
        row = self.elim_row
        self.matrix[[row, index]] = self.matrix[[index, row]]
        if self.matrix[row, row] != 0:
            for i in range(row + 1, self.dimensions[0]):
                if self.matrix[i, row] != 0:
                    self.matrix[i] -= self.matrix[row] * self.matrix[i, row] / self.matrix[row, row]
        self.matrix[np.abs(self.matrix) < 1e-10] = 0
        self.elim_row += 1

    def get_action_mask(self):
        mask = self.matrix[:, self.elim_row] != 0
        mask[:self.elim_row] = False
        if not mask.any():
            mask[self.elim_row] = True
        return mask

    def is_done(self):
        """Return whether elimination has finished or stopped after an invalid pivot."""
        return self.elim_row >= (self.dimensions[0] - 1) or self.done

    # Other utility functions and properties

    def __copy__(self):
        """Copy the pivot position while sharing the underlying matrix."""
        return MatrixState(self.matrix, self.elim_row)

    # noinspection PyProtectedMember
    def __eq__(self, other):
        """
        Checks whether two state are identical

        :param other: State, the other state to compare against
        :return: True if they are the same, False otherwise
        """
        return (self.matrix == other.matrix).all() and self.elim_row == other.elim_row

    def get_input_matrix(self, encoding=0):
        if encoding == 0:
            mask = self.matrix != 0
            mat = deepcopy(self.matrix)
            mat[mask] = 1.0
            col_selector = torch.zeros((1, self.dimensions[1]))
            col_selector[0, self.elim_row] = 1.0
            return torch.vstack((torch.FloatTensor(mat), col_selector))
