"""Rotation-equivariant ResNet built with ``escnn`` (groups C4, C8 and SO(2)).

The architecture mirrors :class:`~src.models.resnet.ResNetSmall`. Every layer commutes with the
group action, and group pooling followed by global average pooling makes the logits invariant.

Theory: Cohen & Welling (2016), Weiler & Cesa (2019). Layers: the ``escnn`` library. The network
itself was written for this project.

Design notes
------------
* Down-sampling uses 2x2 average pooling. A strided convolution on an even grid samples pixels
  0, 2, 4, ..., a set that is not symmetric about the image center, so it would break equivariance
  even for 90-degree rotations.
* C4/C8 features use regular representations: ``N`` channels per field, permuted by a rotation.
* SO(2) features use a band-limited regular representation (irreps 0..L, ``2L + 1`` channels). ReLU
  is not equivariant on irreps, so ``FourierELU`` evaluates the field at ``fourier_samples`` angles,
  applies ELU there, and transforms back.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Sequence

from torch import Tensor, nn

from src.models.base import SPATIAL_STAGES, RotationClassifier, record
from src.models.norms import equivariant_norm
from src.utils.compat import prepare_escnn_import

prepare_escnn_import()
import escnn.nn as enn  # noqa: E402
from escnn import gspaces  # noqa: E402

GROUP_ORDER = {"c4": 4, "c8": 8}


class EquivariantBlock(enn.EquivariantModule):
    """Equivariant residual block: conv-norm-act-conv-norm plus a (projected) skip connection."""

    def __init__(self, in_type: enn.FieldType, activation: Callable[[], enn.EquivariantModule],
                 norm: Callable[[enn.FieldType], enn.EquivariantModule], kernel_size: int, initialize: bool) -> None:
        super().__init__()
        self.act = activation()
        out_type = self.act.in_type
        inner_act = activation()
        pad = kernel_size // 2
        self.in_type, self.out_type = in_type, out_type
        self.body = enn.SequentialModule(
            enn.R2Conv(in_type, out_type, kernel_size, padding=pad, bias=False, initialize=initialize),
            norm(out_type), inner_act,
            enn.R2Conv(out_type, out_type, kernel_size, padding=pad, bias=False, initialize=initialize),
            norm(out_type))
        self.skip = None
        if in_type != out_type:
            self.skip = enn.SequentialModule(
                enn.R2Conv(in_type, out_type, 1, bias=False, initialize=initialize), norm(out_type))

    def forward(self, x: enn.GeometricTensor) -> enn.GeometricTensor:
        shortcut = x if self.skip is None else self.skip(x)
        return self.act(self.body(x) + shortcut)

    def evaluate_output_shape(self, input_shape: tuple[int, ...]) -> tuple[int, ...]:
        return (input_shape[0], self.out_type.size, *input_shape[2:])

    def export(self) -> nn.Module:
        """Convert to plain PyTorch layers (inference only)."""
        self.eval()
        return _PlainBlock(self.body.export(), nn.Identity() if self.skip is None else self.skip.export(),
                           self.act.export())


class _PlainBlock(nn.Module):
    """Exported counterpart of :class:`EquivariantBlock`."""

    def __init__(self, body: nn.Module, skip: nn.Module, act: nn.Module) -> None:
        super().__init__()
        self.body, self.skip, self.act = body, skip, act

    def forward(self, x: Tensor) -> Tensor:
        return self.act(self.body(x) + self.skip(x))


class TieSafeGroupPooling(enn.GroupPooling):
    """Maximum over the orientations of each regular field, with a symmetric gradient.

    The output equals ``enn.GroupPooling``. The difference is the gradient where several orientations
    share the maximum, which is common: after ReLU, many fields are zero in every orientation.
    ``torch.max`` sends the whole gradient to one arbitrary orientation, which is not equivariant and
    visibly corrupts Grad-CAM; ``amax`` splits it evenly.
    """

    def forward(self, x: enn.GeometricTensor) -> enn.GeometricTensor:
        assert x.type == self.in_type
        order = self.in_type.representations[0].size
        return enn.GeometricTensor(x.tensor.unflatten(1, (-1, order)).amax(dim=2), self.out_type)


class EscnnClassifier(RotationClassifier):
    """Equivariant ResNet whose logits are invariant under C4, C8 or SO(2)."""

    family = "escnn"

    def __init__(self, cfg: Any, norm_cfg: Any, num_classes: int, input_size: int, mean: Sequence[float],
                 std: Sequence[float], initialize: bool = True) -> None:
        super().__init__(input_size, mean, std)
        self.symmetry = cfg.symmetry
        if cfg.symmetry == "so2":
            self.gspace = gspaces.rot2dOnR2(N=-1, maximum_frequency=cfg.max_frequency)
            irreps = self.gspace.fibergroup.bl_irreps(cfg.max_frequency)

            def activation(fields: int) -> enn.EquivariantModule:
                return enn.FourierELU(self.gspace, fields, irreps, type="regular", N=cfg.fourier_samples, inplace=False)
        else:
            self.gspace = gspaces.rot2dOnR2(N=GROUP_ORDER[cfg.symmetry])

            def activation(fields: int) -> enn.EquivariantModule:
                return enn.ReLU(enn.FieldType(self.gspace, fields * [self.gspace.regular_repr]), inplace=False)

        norm, k = equivariant_norm(norm_cfg), cfg.kernel_size
        # RGB values do not change when an image is rotated: three trivial (scalar) fields.
        self.input_type = enn.FieldType(self.gspace, 3 * [self.gspace.trivial_repr])
        stem_act = activation(cfg.width)
        self.stem = enn.SequentialModule(
            enn.R2Conv(self.input_type, stem_act.in_type, k, padding=k // 2, bias=False, initialize=initialize),
            norm(stem_act.in_type), stem_act)
        current = stem_act.in_type
        for i, (blocks, stride) in enumerate(zip(cfg.blocks, cfg.downsample)):
            fields = cfg.width * 2**i
            layers: list[enn.EquivariantModule] = [enn.PointwiseAvgPool2D(current, 2)] if stride == 2 else []
            for _ in range(blocks):
                block = EquivariantBlock(current, lambda f=fields: activation(f), norm, k, initialize)
                layers.append(block)
                current = block.out_type
            self.add_module(f"stage{i + 1}", enn.SequentialModule(*layers))
        self.stage_types = {"stem": stem_act.in_type, **{f"stage{i}": getattr(self, f"stage{i}").out_type for i in (1, 2, 3)}}

        # Fiber-invariant map: afterwards channels no longer depend on orientation.
        fields = len(current)
        if cfg.symmetry == "so2":
            scalars = enn.FieldType(self.gspace, fields * [self.gspace.trivial_repr])
            self.invariant: enn.EquivariantModule = enn.SequentialModule(
                enn.R2Conv(current, scalars, 1, bias=False, initialize=initialize),
                enn.InnerBatchNorm(scalars), enn.ELU(scalars))
        else:
            self.invariant = TieSafeGroupPooling(current)
        self.dropout = nn.Dropout(cfg.dropout)
        self.fc = nn.Linear(fields, num_classes)

    def _run(self, x: Tensor, stages: dict[str, Tensor] | None) -> Tensor:
        field = enn.GeometricTensor(x, self.input_type)
        for name in SPATIAL_STAGES:
            field = getattr(self, name)(field)
            record(stages, name, field.tensor)
        pooled = self.invariant(field).tensor.mean(dim=(2, 3))
        record(stages, "pooled", pooled)
        return self.fc(self.dropout(pooled))

    # ---- group action on features ---------------------------------------------------------
    def in_group(self, angle: float) -> bool:
        if self.symmetry == "so2":
            return True
        step = 360.0 / GROUP_ORDER[self.symmetry]
        return abs(angle / step - round(angle / step)) < 1e-6

    def fiber_action(self, stage: str, feature: Tensor, angle: float) -> Tensor:
        """Apply rho(theta) to the channels: a cyclic shift for C4/C8, 2x2 rotation blocks for SO(2).

        For C4/C8 and an angle outside the group, the nearest group element is used; callers can
        detect that case with :meth:`in_group`. The spatial resampling is done by the caller with
        the same interpolation as for every other model, instead of ``GeometricTensor.transform``,
        whose SciPy spline would give equivariant models a different interpolation error.
        """
        group = self.gspace.fibergroup
        if self.symmetry == "so2":
            element = group.element(math.radians(angle % 360.0))
        else:
            order = GROUP_ORDER[self.symmetry]
            element = group.element(int(math.floor(angle * order / 360.0 + 0.5)) % order)
        return self.stage_types[stage].transform_fibers(feature, element)

    # ---- export ---------------------------------------------------------------------------
    def export(self) -> nn.Module:
        """Return an equivalent plain-PyTorch model for inference.

        Raises ``NotImplementedError`` for SO(2): escnn has no export for Fourier nonlinearities.
        """
        if self.symmetry == "so2":
            raise NotImplementedError("escnn cannot export Fourier nonlinearities (SO(2) model).")
        self.eval()
        return _ExportedClassifier(self)


def _export_sequential(module: enn.SequentialModule) -> nn.Sequential:
    layers = [nn.AvgPool2d(m.kernel_size, m.stride) if isinstance(m, enn.PointwiseAvgPool2D) else m.export()
              for m in module.children()]
    return nn.Sequential(*layers)


class _ExportedClassifier(nn.Module):
    """Plain-PyTorch copy of :class:`EscnnClassifier` with expanded filters."""

    def __init__(self, source: EscnnClassifier) -> None:
        super().__init__()
        self.input_size = source.input_size
        self.register_buffer("mean", source.mean.clone())
        self.register_buffer("std", source.std.clone())
        self.features = nn.Sequential(*[_export_sequential(getattr(source, name)) for name in SPATIAL_STAGES])
        self.invariant = source.invariant.export()
        self.fc = source.fc
        self.eval()

    preprocess = RotationClassifier.preprocess

    def forward(self, x: Tensor) -> Tensor:
        return self.fc(self.invariant(self.features(self.preprocess(x))).mean(dim=(2, 3)))
