import tempfile
import unittest

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from torch import nn

from training.regularizers import (attach_l0_gates, check_gates_used, fold_gates_into_adapter, fold_gates_into_model,
                                  l0_penalty, l2_penalty)


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(16, 8)
        self.proj = nn.Linear(8, 8)
        self.out = nn.Linear(8, 4)

    def forward(self, input_ids):
        return self.out(torch.relu(self.proj(self.emb(input_ids))))


def lora_model():
    torch.manual_seed(0)
    model = get_peft_model(Tiny(), LoraConfig(r=4, lora_alpha=4, target_modules=["proj", "out"]))
    for name, p in model.named_parameters():
        if "lora_B" in name:
            nn.init.normal_(p)  # nonzero B so the adapter changes outputs
    return model


class RegularizersTest(unittest.TestCase):
    def test_l2_is_sum_of_squares_of_trainable_lora_weights(self):
        model = lora_model()
        attach_l0_gates(model)
        expected = sum(p.pow(2).sum() for n, p in model.named_parameters() if "lora_" in n)
        self.assertTrue(torch.allclose(l2_penalty(model), expected))

    def test_l0_gates_run_and_penalty_pushes_gates_closed(self):
        model = lora_model()
        gates = attach_l0_gates(model)
        ids = torch.tensor([[1, 2, 3]])
        check_gates_used(model, gates, ids)
        before = l0_penalty(gates).item()
        optimizer = torch.optim.SGD([g.log_alpha for _, g in gates], lr=10.0)
        for _ in range(20):
            optimizer.zero_grad()
            l0_penalty(gates).backward()
            optimizer.step()
        self.assertLess(l0_penalty(gates).item(), before)

    def test_bypassed_gates_are_reported(self):
        model = lora_model()
        gates = attach_l0_gates(model)
        with self.assertRaisesRegex(RuntimeError, "never ran"):
            check_gates_used(model, gates[:1] + [("fake", type(gates[0][1])(4))], torch.tensor([[1]]))

    def test_folded_adapter_reproduces_gated_eval_outputs(self):
        model = lora_model()
        gates = attach_l0_gates(model)
        with torch.no_grad():
            gates[0][1].log_alpha[:2] = -20.0  # close two ranks for real
        model.eval()
        ids = torch.tensor([[1, 5, 7, 9]])
        with torch.no_grad():
            gated = model(input_ids=ids)
        with tempfile.TemporaryDirectory() as tmp:
            model.save_pretrained(tmp)
            self.assertEqual(fold_gates_into_adapter(tmp, gates), 2)
            from safetensors.torch import load_file
            self.assertFalse([k for k in load_file(f"{tmp}/adapter_model.safetensors") if "l0_gate" in k])
            torch.manual_seed(1)
            fresh = PeftModel.from_pretrained(Tiny(), tmp)
            fresh.base_model.model.load_state_dict(
                {k: v for k, v in model.base_model.model.state_dict().items() if "lora_" not in k and "l0_gate" not in k},
                strict=False)
            fresh.eval()
            with torch.no_grad():
                self.assertTrue(torch.allclose(fresh(input_ids=ids), gated, atol=1e-6))

    def test_fold_into_model_keeps_eval_outputs_and_removes_gates(self):
        model = lora_model()
        gates = attach_l0_gates(model)
        with torch.no_grad():
            gates[1][1].log_alpha[:3] = -20.0
        model.eval()
        ids = torch.tensor([[2, 4, 6]])
        with torch.no_grad():
            gated = model(input_ids=ids)
            fold_gates_into_model(model, gates)
            self.assertTrue(torch.allclose(model(input_ids=ids), gated, atol=1e-6))
        self.assertFalse([n for n, _ in model.named_parameters() if "l0_gate" in n])


if __name__ == "__main__":
    unittest.main()
