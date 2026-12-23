"""L2 and L0 penalties for LoRA adapters.

L2: sum of squared trainable LoRA weights, added to the loss (not decoupled AdamW decay).
L0: one hard-concrete gate per LoRA rank component (Louizos et al. 2018, arXiv:1712.01312).
The gate scales the lora_A output, and the penalty is the mean probability that a gate is open.
Gates are folded into lora_A rows when the adapter is saved, so the exported adapter is plain LoRA.
"""

from __future__ import annotations

import math
from pathlib import Path

import torch
from torch import nn

BETA, GAMMA, ZETA = 2 / 3, -0.1, 1.1
GATE_PREFIX = "l0_gate_"


class HardConcreteGate(nn.Module):
    def __init__(self, size: int, init_keep: float = 0.9):
        super().__init__()
        self.log_alpha = nn.Parameter(torch.full((size,), math.log(init_keep / (1 - init_keep))))

    def forward(self) -> torch.Tensor:
        self.calls = getattr(self, "calls", 0) + 1
        if self.training:
            # Noise is drawn by resample(), not here: gradient checkpointing reruns this hook in backward,
            # and a fresh draw there would not match the forward pass.
            u = getattr(self, "u", None)
            if u is None:
                u = self.resample()
            s = torch.sigmoid((u.log() - (1 - u).log() + self.log_alpha) / BETA)
        else:
            s = torch.sigmoid(self.log_alpha)
        return (s * (ZETA - GAMMA) + GAMMA).clamp(0, 1)

    def resample(self) -> torch.Tensor:
        self.u = torch.rand_like(self.log_alpha.detach()).clamp(1e-6, 1 - 1e-6)
        return self.u

    def open_probability(self) -> torch.Tensor:
        return torch.sigmoid(self.log_alpha - BETA * math.log(-GAMMA / ZETA))


def lora_layers(model: nn.Module):
    for name, module in model.named_modules():
        lora_a = getattr(module, "lora_A", None)
        if isinstance(lora_a, nn.ModuleDict) and "default" in lora_a:
            yield name, module


def attach_l0_gates(model: nn.Module, init_keep: float = 0.9) -> list[tuple[str, HardConcreteGate]]:
    # shortcut: only the "default" adapter is gated; extend if the runner ever trains several adapters.
    gates = []
    for name, module in lora_layers(model):
        linear = module.lora_A["default"]
        gate = HardConcreteGate(linear.out_features, init_keep).to(linear.weight.device)
        setattr(module, GATE_PREFIX + "default", gate)
        gate.handle = linear.register_forward_hook(lambda _m, _args, out, g=gate: out * g().to(out.dtype))
        gates.append((name, gate))
    if not gates:
        raise ValueError("No LoRA layers found to gate")
    return gates


def check_gates_used(model: nn.Module, gates, input_ids: torch.Tensor) -> None:
    for _, gate in gates:
        gate.calls = 0
    model(input_ids=input_ids)  # grad enabled, as in training, so the same LoRA code path runs
    unused = [name for name, gate in gates if gate.calls == 0]
    if unused:
        raise RuntimeError(f"{len(unused)}/{len(gates)} L0 gates never ran (fused LoRA path?), e.g. {unused[:3]}")


def l2_penalty(model: nn.Module) -> torch.Tensor:
    weights = [p for n, p in model.named_parameters() if p.requires_grad and GATE_PREFIX not in n]
    return sum(p.float().pow(2).sum() for p in weights)


def l0_penalty(gates) -> torch.Tensor:
    probs = torch.cat([gate.open_probability() for _, gate in gates])
    return probs.mean()


def gate_stats(gates) -> dict:
    with torch.no_grad():
        values = torch.cat([gate.eval()() for _, gate in gates])
        for _, gate in gates:
            gate.train()
    return {"l0_open_fraction": (values > 0).float().mean().item(), "l0_gates": values.numel()}


def fold_gates_into_model(model: nn.Module, gates) -> None:
    """Bake deterministic gates into lora_A weights and drop the gates, e.g. before merging for GGUF export."""
    with torch.no_grad():
        for name, gate in gates:
            module = model.get_submodule(name)
            linear = module.lora_A["default"]
            gate.eval()
            linear.weight.mul_(gate().to(linear.weight.dtype)[:, None])
            gate.handle.remove()
            delattr(module, GATE_PREFIX + "default")


def fold_gates_into_adapter(adapter_dir: Path, gates) -> int:
    """Scale lora_A rows in a saved adapter by the deterministic gate values."""
    from safetensors.torch import load_file, save_file

    path = Path(adapter_dir) / "adapter_model.safetensors"
    tensors = load_file(str(path))
    folded = 0
    with torch.no_grad():
        for name, gate in gates:
            key = f"{name}.lora_A.weight"
            if key not in tensors:
                raise KeyError(f"Saved adapter has no {key}")
            was_training = gate.training
            gate.eval()
            z = gate().to(tensors[key].device, tensors[key].dtype)
            gate.train(was_training)
            tensors[key] = tensors[key] * z[:, None]
            folded += 1
    if folded != sum(1 for k in tensors if k.endswith("lora_A.weight")):
        raise ValueError("Not every lora_A tensor in the adapter had a gate")
    tensors = {k: v for k, v in tensors.items() if GATE_PREFIX not in k}  # PEFT saves trainable gates too
    save_file(tensors, str(path), metadata={"format": "pt"})
    return folded
