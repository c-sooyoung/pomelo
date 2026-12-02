import math

import torch
from torch.nn.functional import mse_loss
from tqdm import tqdm


class ADSolver:
    """Fit diffraction intensities with PyTorch autograd and Adam.

    ``object_lr`` and ``probe_lr`` override the shared ``lr`` for
    ``model.object`` and ``model.probe`` respectively.
    """

    def __init__(
        self,
        lr: float = 1e-2,
        object_lr: float | None = None,
        probe_lr: float | None = None,
        name: str = "AD",
    ) -> None:
        
        self.lr = lr
        self.object_lr = object_lr
        self.probe_lr = probe_lr
        self.name = name

    @torch.enable_grad()
    def run(
        self,
        model,
        data,
        iterations: int,
        batch_size: int = 16,
    ) -> list[float]:
        
        values = data.cbed.detach()
        scan_height, scan_width, _, _ = values.shape

        parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
        device = parameters[0].device
        # different learning rates for probe and object
        rate_overrides = {
            id(getattr(model, name)): rate
            for name, rate in (("object", self.object_lr), ("probe", self.probe_lr))
            if rate is not None
        }
        parameters_by_rate: dict[float, list[torch.Tensor]] = {}
        for parameter in parameters:
            rate = rate_overrides.get(id(parameter), self.lr)
            parameters_by_rate.setdefault(rate, []).append(parameter)
        groups = [{"params": group, "lr": rate} for rate, group in parameters_by_rate.items()]
        optimizer = torch.optim.Adam(groups, lr=self.lr)
        num_positions = scan_height * scan_width
        history = []

        with tqdm(range(iterations), desc=self.name, unit="iter") as progress:
            for _ in progress:
                indices = torch.randperm(num_positions, device=values.device)
                squared_error = torch.zeros((), device=device)
                for batch in indices.split(batch_size):
                    optimizer.zero_grad(set_to_none=True)
                    prediction = model.predict_intensity(batch.to(device))
                    target = values[batch // scan_width, batch % scan_width].to(prediction).clamp_min(0)
                    if data.is_amplitude:
                        target.square_()
                    loss = mse_loss(prediction, target)
                    loss.backward()
                    optimizer.step()
                    squared_error = squared_error + loss.detach() * target.numel()

                rmse = math.sqrt(squared_error.item() / values.numel())
                history.append(rmse)
                progress.set_postfix_str(f"Intensity RMSE={rmse:.6g}", refresh=False)
        return history
