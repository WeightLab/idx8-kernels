"""Which op breaks CUDA-graph capture of a Qwen3-MoE decode step (grouped_mm experts)?"""
import sys, traceback, torch
sys.path[:] = [p for p in sys.path if p not in ("", ".")]
from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM, StaticCache
torch.manual_seed(0)
cfg = Qwen3MoeConfig(vocab_size=1024, hidden_size=256, intermediate_size=512, moe_intermediate_size=128,
                     num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=64,
                     num_experts=16, num_experts_per_tok=4)
m = Qwen3MoeForCausalLM(cfg).to("cuda", torch.bfloat16).eval()
print("experts impl", m.config._experts_implementation)
cache = StaticCache(config=m.config, max_cache_len=40)
ids = torch.randint(0, 1024, (1, 16), device="cuda")
tok = torch.zeros(1, 1, dtype=torch.long, device="cuda"); pos = torch.full((1,), 16, device="cuda")
with torch.no_grad():
    m(input_ids=ids, past_key_values=cache, cache_position=torch.arange(16, device="cuda"))
    side = torch.cuda.Stream(); side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(2):
            m(input_ids=tok, past_key_values=cache, cache_position=pos)
    torch.cuda.current_stream().wait_stream(side); torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        m(input_ids=tok, past_key_values=cache, cache_position=pos)
        print("no synchronising op in an eager step")
    except Exception:
        traceback.print_exc(limit=-6)
    torch.cuda.set_sync_debug_mode(0)
    for mode in ("global", "relaxed"):
        g = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(g, capture_error_mode=mode):
                m(input_ids=tok, past_key_values=cache, cache_position=pos)
            print("capture OK", mode)
        except Exception as e:
            print("capture FAILED", mode, repr(e)[:120])
