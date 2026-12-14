"""CPU checks for the results in the README. Run from the repository root."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scipy.io import loadmat
from scipy.sparse.csgraph import structural_rank
import torch

from aelim import engine
from aelim.algorithms.deepmcts import MCTSAgent
from aelim.memory.list import MemorySimple
from aelim.models.graph_dual import GraphDualModel


def make_agent():
    return MCTSAgent(GraphDualModel([16, 15], True), MemorySimple(0), search_depth=10)


class ReproductionTests(unittest.TestCase):
    def setUp(self):
        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)

    def check_export(self, matrix, agent):
        permutation = engine.test_step_export(matrix, agent)
        self.assertEqual(permutation.shape, (15, 15))
        self.assertEqual(permutation.nnz, 15)
        np.testing.assert_array_equal((permutation.T @ permutation).toarray(), np.eye(15))
        np.testing.assert_array_equal(permutation.data, np.ones(15))
        return permutation @ matrix

    def test_training(self):
        np.random.seed(1)
        torch.manual_seed(1)
        matrix = np.random.random((15, 15))
        matrix[matrix < 0.7] = 0
        matrix += np.eye(15)
        agent = make_agent()
        with TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "model.pt"
            self.assertTrue(engine.train_step(matrix, checkpoint, agent))
            weights = torch.load(checkpoint, weights_only=True)
            agent.model.load_state_dict(weights)
        self.assertEqual(engine.test_step_base(matrix, agent), -1)
        self.check_export(matrix, agent)

    def test_bundled_matrices(self):
        np.random.seed(0)
        torch.manual_seed(0)
        agent = make_agent()
        files = sorted(Path("create_test/test_set_colmd").glob("*.mat"))
        self.assertEqual(len(files), 100)
        scores = {}
        for path in files:
            data = loadmat(path, spmatrix=True)
            matrix = data["S"].toarray()
            columns = data["P"].ravel().astype(int) - 1
            # Search even on singular inputs to preserve the random sequence.
            ordered = self.check_export(matrix, agent)
            agent.memory.clear()
            if structural_rank(data["S"]) < len(matrix):
                continue
            factors = (
                engine.factorize(matrix),
                engine.factorize(matrix[:, columns]),
                engine.factorize(ordered, mcts=True),
            )
            scores[path.name] = tuple(lu.L.nnz + lu.U.nnz for lu in factors)

        self.assertEqual(list(scores.items())[:5], [
            ("1.mat", (126, 118, 120)),
            ("10.mat", (143, 140, 111)),
            ("100.mat", (152, 122, 105)),
            ("11.mat", (160, 129, 110)),
            ("14.mat", (158, 134, 120)),
        ])
        values = np.array(list(scores.values()))
        self.assertEqual(len(values), 88)
        np.testing.assert_array_equal(values.sum(axis=0), [13299, 11581, 10291])
        wins = (values[:, 2:] < values[:, :2]).sum(axis=0)
        np.testing.assert_array_equal(wins, [88, 76])
        print("Mean factor counts (naive, ColAMD, MCTS)", values.mean(axis=0))
