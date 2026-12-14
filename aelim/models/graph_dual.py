import torch

from ..environment.state import MatrixState


class NormActivation(torch.nn.Module):

    def __init__(self, dim=-1):
        super().__init__()
        self.dim = dim

    def forward(self, tensor):
        tensor = tensor ** 2
        length = tensor.sum(dim=self.dim, keepdim=True)
        return tensor / length


class GraphDualModel(torch.nn.Module):

    def __init__(self, dimensions, stop_move: bool = False):
        """Build the value and pivot policy heads for the encoded matrix dimensions."""
        super(GraphDualModel, self).__init__()
        self.dimensions = dimensions
        output_dims = [((dimensions[0])//2)//2,
                       ((dimensions[1])//2)//2]
        self.mlp = torch.nn.Sequential(
            # 1 * n * m -> 3 * n * m
            torch.nn.Conv2d(in_channels=1, out_channels=3,
                            kernel_size=3, padding=1),
            torch.nn.ReLU(),

            # 3 * n * m -> 6 * floor(n/2) * ceil(m/2)
            torch.nn.MaxPool2d(kernel_size=2),

            # 6 * floor(n/2) * ceil(m/2) -> 6 * ceil(n/2) * ceil(m/2)
            torch.nn.Conv2d(in_channels=3, out_channels=6,
                            kernel_size=5, padding=2),
            torch.nn.ReLU(),

            # 6 * floor(n/2) * ceil(m/2) -> 6 * ceil(ceil(n/2)/2) * ceil(ceil(m/2)/2)
            torch.nn.MaxPool2d(kernel_size=2),

            torch.nn.Flatten(),
            # 6 * floor(ceil(n/2)/2) * ceil(ceil(m/2)/2)
            torch.nn.Linear(6 * output_dims[0]
                            * output_dims[1], (dimensions[0]*2)//2),
            torch.nn.ReLU()
        )
        self.value_head = torch.nn.Sequential(
            torch.nn.Linear((dimensions[0]*2)//2, 16),
            torch.nn.ReLU(),
            torch.nn.Linear(16, 1),
        )
        self.policy_head = torch.nn.Sequential(
            torch.nn.Linear((dimensions[0]*2)//2, dimensions[1]),
            NormActivation(dim=-1),
        )
        self.optimizer = torch.optim.Adam(self.parameters())

    def forward(self, state: MatrixState) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the state value and pivot probabilities for the current matrix."""
        x = state.get_input_matrix()
        x = torch.unsqueeze(x, dim=0)
        x = torch.unsqueeze(x, dim=0)
        x = self.mlp(x)
        value = self.value_head(x)
        policy = self.policy_head(x)
        return value, policy

    @staticmethod
    def _loss_p(predicted, target):
        loss = torch.sum(-target * ((1e-8 + predicted).log()))
        return loss

    @staticmethod
    def _loss_v(predicted, target):
        criterion = torch.nn.MSELoss()
        loss = criterion(predicted, target)
        return loss

    def fit(self, state, v, p):
        self.optimizer.zero_grad()
        self.train()
        v = v.reshape(1)
        pred_v, pred_p = self(state)
        v_loss = self._loss_v(pred_v[0], v)
        p_loss = self._loss_p(pred_p[0], p)
        loss = v_loss + p_loss
        loss.backward()
        self.optimizer.step()
        return v_loss.item(), p_loss.item()
