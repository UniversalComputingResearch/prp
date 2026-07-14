"""Reference implementation of the Parametrized Random Projection layer.

For an input whose last dimension is in_features, the layer computes

    y = ((x * alpha) @ P) * weight + bias

Here P is fixed after initialization. The trainable quantities are alpha,
weight, and (when enabled) bias.
"""

import math

import torch
from torch import Tensor, nn


class ParametrizedRandomProjection(nn.Module):
    """Fixed projection with learned input and output reparameterization.

    Setting bias to False removes the output bias parameter. Setting persistent
    to False leaves an internally generated projection out of state_dict; the
    seed is retained as extra state and the projection is regenerated on load.
    A user-supplied fixed_proj must be supplied again when loading such a layer.
    Use layer.to(dtype=...) (or the dtype constructor argument) to keep the
    parameters and projection in the same precision as a dense layer.
    """

    def __init__(self, in_features: int, out_features: int,
                 projection_type: str = "random", fixed_proj: Tensor | None = None,
                 bias: bool = True, persistent: bool = True, seed: int | None = None,
                 device=None, dtype=None) -> None:
        super().__init__()
        if in_features <= 0 or out_features <= 0:
            raise ValueError("in_features and out_features must be positive")
        self.in_features, self.out_features = in_features, out_features
        self.projection_type = projection_type
        self.persistent = persistent
        self.bias_enabled = bias
        self._generated_projection = fixed_proj is None
        # With no explicit seed, draw one from PyTorch's global RNG. Therefore
        # torch.manual_seed makes construction reproducible while successive
        # layer instances receive different seeds.
        self.seed = int(torch.empty((), dtype=torch.int64).random_().item()) if seed is None else int(seed)
        factory_kwargs = {"device": device, "dtype": dtype}
        self.alpha = nn.Parameter(torch.empty(in_features, **factory_kwargs))
        self.weight = nn.Parameter(torch.empty(out_features, **factory_kwargs))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features, **factory_kwargs))
        else:
            self.register_parameter("bias", None)
        if fixed_proj is not None:
            if fixed_proj.shape != (in_features, out_features):
                raise ValueError(f"fixed_proj must have shape ({in_features}, {out_features})")
            self.register_buffer("fixed_proj", fixed_proj.detach().to(**factory_kwargs), persistent=persistent)
        else:
            self.register_buffer("fixed_proj", self._make_projection(**factory_kwargs), persistent=persistent)
        self.reset_parameters()

    def _make_projection(self, device=None, dtype=None) -> Tensor:
        shape = (self.in_features, self.out_features)
        std = 1.0 / math.sqrt(self.in_features)
        generator = torch.Generator(device=device).manual_seed(self.seed)
        if self.projection_type == "random":
            return torch.randn(shape, device=device, dtype=dtype, generator=generator) * std
        if self.projection_type == "uniform":
            return (torch.rand(shape, device=device, dtype=dtype, generator=generator) * 2.0 - 1.0) * std * math.sqrt(3.0)
        if self.projection_type == "sparse":
            samples = torch.rand(shape, device=device, dtype=dtype, generator=generator)
            scale = math.sqrt(3.0 / self.in_features)
            projection = torch.where(samples < 1 / 6, -scale, torch.where(samples >= 5 / 6, scale, 0.0))
            return projection.to(dtype=dtype) if dtype is not None else projection
        if self.projection_type == "orthogonal":
            # QR gives the same semi-orthogonal layout as nn.init.orthogonal_,
            # while allowing an explicit generator for reproducible buffers.
            transposed = self.in_features < self.out_features
            qr_shape = (max(shape), min(shape))
            # CPU QR does not implement float16/bfloat16; construct in float32
            # and cast back so the public layer still honors the requested dtype.
            qr_dtype = dtype
            if device is None or torch.device(device).type == "cpu":
                if dtype in (torch.float16, torch.bfloat16):
                    qr_dtype = torch.float32
            matrix = torch.randn(qr_shape, device=device, dtype=qr_dtype, generator=generator)
            q, r = torch.linalg.qr(matrix)
            q = q * torch.sign(torch.diag(r)).unsqueeze(0)
            projection = q.T.contiguous() if transposed else q
            return projection.to(dtype=dtype) if dtype is not None else projection
        raise ValueError("projection_type must be random, uniform, sparse, or orthogonal")

    def reset_parameters(self) -> None:
        std = 1.0 / math.sqrt(self.in_features)
        nn.init.normal_(self.alpha, mean=1.0, std=std)
        nn.init.normal_(self.weight, mean=1.0, std=std)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def get_extra_state(self):
        return {"seed": self.seed}

    def set_extra_state(self, state) -> None:
        if isinstance(state, dict) and "seed" in state:
            self.seed = int(state["seed"])
            if not self.persistent and getattr(self, "_generated_projection", True):
                replacement = self._make_projection(
                    device=self.fixed_proj.device, dtype=self.fixed_proj.dtype
                )
                self.fixed_proj.copy_(replacement)

    def forward(self, x: Tensor) -> Tensor:
        if x.shape[-1] != self.in_features:
            raise ValueError(f"expected last dimension {self.in_features}, got {x.shape[-1]}")
        output = (x * self.alpha).matmul(self.fixed_proj) * self.weight
        return output + self.bias if self.bias is not None else output

    def extra_repr(self) -> str:
        return (f"in_features={self.in_features}, out_features={self.out_features}, "
                f"projection_type='{self.projection_type}', bias={self.bias_enabled}, "
                f"persistent={self.persistent}, seed={self.seed}")
