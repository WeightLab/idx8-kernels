"""measure_graph's generation loop (static cache, one step at a time) must give
the tokens generate() gives, on tiny random Qwen3 and Qwen3-MoE models. Runs on
the CPU with graph=False: the CUDA graph replays exactly these steps.

    python -m unittest test_e2e_loop      (needs torch and transformers)
"""
import os, sys, types, unittest

# This directory's kernels.py would shadow transformers' optional `kernels`
# package (and fail without cupy): import transformers with it off the path.
_dirs = ("", ".", os.getcwd(), os.path.dirname(os.path.abspath(__file__)))
_here = [p for p in sys.path if p in _dirs]
sys.path[:] = [p for p in sys.path if p not in _dirs]
try:
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM, Qwen3MoeConfig, Qwen3MoeForCausalLM
except ImportError as e:                        # printed as SKIP by unittest
    torch = None
    _why = f"needs torch and transformers ({e})"
finally:
    sys.path[:0] = _here


@unittest.skipIf(torch is None, "" if torch else _why)
class GraphLoop(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # e2e.py imports cupy and the runtime; neither is used by measure_graph.
        for mod, attrs in (("cupy", {}), ("runtime", {"CompressedModel": None})):
            if mod not in sys.modules:
                m = types.ModuleType(mod)
                m.__dict__.update(attrs)
                sys.modules[mod] = m
        from e2e import measure_graph
        cls.measure_graph = staticmethod(measure_graph)

    def check(self, model):
        torch.manual_seed(1)
        model = model.to(torch.float32).eval()
        ids = torch.randint(0, 300, (1, 20))
        ref = model.generate(ids, max_new_tokens=15, min_new_tokens=15, do_sample=False,
                             use_cache=True)[0, 20:].tolist()
        got = self.measure_graph(model, ids, 15, 1, graph=False)["tokens"]
        self.assertEqual(got, ref)

    def test_dense(self):
        torch.manual_seed(0)
        self.check(Qwen3ForCausalLM(Qwen3Config(
            vocab_size=300, hidden_size=64, intermediate_size=128, num_hidden_layers=3,
            num_attention_heads=4, num_key_value_heads=2, head_dim=16)))

    def test_moe(self):
        torch.manual_seed(0)
        self.check(Qwen3MoeForCausalLM(Qwen3MoeConfig(
            vocab_size=300, hidden_size=64, intermediate_size=128, moe_intermediate_size=32,
            num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
            num_experts=8, num_experts_per_tok=2)))


if __name__ == "__main__":
    unittest.main()
