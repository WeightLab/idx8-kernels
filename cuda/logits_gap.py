"""Why do the fused idx8 tokens diverge from BF16 (e2e.py: first divergence at index 81 on an A100 and an RTX 6000 Ada)?

Teacher-forced comparison of the logits of the BF16 model and of the idx8 fused model (variant 4) on the
same prefix at every decode step, so one different token cannot change what the next steps see:
  1. BF16 model, greedy, 128 new tokens: tokens T and logits A (static cache, one token per step, eager).
  2. The BF16 model again, fed the same tokens T: A2. Run-to-run noise of BF16 itself on the same prefix (a second free
     greedy run is not used: it can take other tokens at ties, and then its logits are on another prefix).
  3. idx8 fused model fed T at every step: logits B (and its own argmax each step).
  4. Per step: does argmax(B) differ from argmax(A)? by how much do the logits differ? In BF16 steps of the
     top logit, how large was the reference margin at each mismatch? (logits_gap_analysis.analyse)
    python logits_gap.py --source DIR --idx8 DIR --out results/X/logits_gap.json [--prompt 512 --new 128]
Hypothesis under test: the divergence is a near tie at BF16 resolution flipped by a different summation order, not a
decoding error. It is refuted if a mismatch has a margin of more than 2 BF16 steps. The control is BF16 against itself:
if A != A2 the reference is not bit-repeatable, and the fused model is judged against that noise (its mismatch count
against the BF16-vs-BF16 count).
"""
import argparse, json, sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, StaticCache

from e2e import TEXT, free
from logits_gap_analysis import analyse
from runtime import CompressedModel


def run_loop(model, ids, new, forced=None):
    """Greedy decode of `new` tokens one at a time; with `forced`, those tokens are fed instead of the model's own.
    Returns (own argmax per step, logits [new][vocab] as float32 on the CPU)."""
    dev, L = ids.device, ids.shape[1]
    cache = StaticCache(config=model.config, max_cache_len=L + new)
    own, logits = [], []
    with torch.no_grad():
        lg = model(input_ids=ids, past_key_values=cache, cache_position=torch.arange(L, device=dev),
                   use_cache=True).logits[:, -1].float()
        for k in range(new):
            logits.append(lg[0].cpu())
            own.append(int(lg.argmax(-1)))
            if k == new - 1:
                break
            nxt = own[-1] if forced is None else forced[k]
            lg = model(input_ids=torch.tensor([[nxt]], device=dev), past_key_values=cache,
                       cache_position=torch.tensor([L + k], device=dev), use_cache=True).logits[:, -1].float()
    return own, torch.stack(logits)


def records(A, B):
    """One record per step for logits_gap_analysis.analyse (A = reference, B = other), plus the top-2 of A."""
    out = []
    for i in range(A.shape[0]):
        a, b = A[i], B[i]
        a1, b1 = int(a.argmax()), int(b.argmax())
        top2 = torch.topk(a, 2)
        out.append({"step": i, "a1": a1, "a1v": float(a[a1]), "a_at_b1": float(a[b1]), "b1": b1,
                    "dmax": float((a - b).abs().max()), "a_margin_top2": float(top2.values[0] - top2.values[1])})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True); ap.add_argument("--idx8", required=True)
    ap.add_argument("--prompt", type=int, default=512); ap.add_argument("--new", type=int, default=128)
    ap.add_argument("--offsets", type=int, nargs="*", default=[0],
                    help="character offsets into the wikitext file; one prompt of --prompt tokens each (0 is e2e.py's prompt)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.source)
    text = TEXT.read_text()
    prompts = [tok(text[o:o + 40000], return_tensors="pt").input_ids[:, : a.prompt].cuda() for o in a.offsets]
    assert all(p.shape[1] == a.prompt for p in prompts), "a prompt is shorter than --prompt tokens; lower the offsets"
    ref = AutoModelForCausalLM.from_pretrained(a.source, dtype=torch.bfloat16, device_map="cuda").eval()
    refs = []
    for n, ids in enumerate(prompts):
        T, A = run_loop(ref, ids, a.new)
        T2, A2 = run_loop(ref, ids, a.new, forced=T)     # the same BF16 model again on the same prefix: its own run-to-run noise
        refs.append((T, A, A2, bool(torch.equal(A, A2)), float((A - A2).abs().max())))
    for t in list(ref.parameters()) + list(ref.buffers()):
        t.data = torch.empty(0, dtype=t.dtype)
    del ref
    free()
    cm = CompressedModel(a.source, a.idx8, "idx8", pipeline=False, cache_gb=0.0, experts="grouped",
                         embed_rows=True, kernel=4, syms=3, graph=False, fused=4)
    per = []
    for o, ids, (T, A, A2, rep, d2) in zip(a.offsets, prompts, refs):
        own_B, B = run_loop(cm.model, ids, a.new, forced=T)
        free_run, _ = run_loop(cm.model, ids, a.new)      # the fused model on its own greedy path
        recs = records(A, B)
        per.append({"offset": o, "bf16_repeatable": rep, "bf16_vs_rerun_max_abs_dlogit": d2,
                    "fused_free_running_first_divergence_from_bf16": next((i for i, (x, y) in enumerate(zip(free_run, T)) if x != y), None),
                    "teacher_forced": analyse(recs), "bf16_vs_bf16_rerun_teacher_forced": analyse(records(A, A2)), "tokens_bf16": T,
                    "top2_margin_of_bf16_at_each_step": [r["a_margin_top2"] for r in recs]})
    res = {"source": a.source, "prompt_tokens": a.prompt, "new": a.new, "gpu": torch.cuda.get_device_name(),
           "torch": torch.__version__, "prompts": per,
           "total_steps": sum(p["teacher_forced"]["steps"] for p in per),
           "total_mismatches": sum(p["teacher_forced"]["mismatches"] for p in per),
           "total_mismatches_bf16_vs_bf16_rerun": sum(p["bf16_vs_bf16_rerun_teacher_forced"]["mismatches"] for p in per),
           "all_bf16_repeatable": all(p["bf16_repeatable"] for p in per),
           "all_mismatches_explained": all(p["teacher_forced"]["all_explained"] for p in per)}
    print(json.dumps({"summary": {k: v for k, v in res.items() if k != "prompts"},
                      "per_prompt": [{k: v for k, v in p.items() if k not in ("tokens_bf16", "top2_margin_of_bf16_at_each_step")} for p in per]}, indent=1))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))
    ok = res["all_mismatches_explained"]
    print(f"RESULT: fused vs BF16: {res['total_mismatches']} argmax mismatches in {res['total_steps']} steps; BF16 vs BF16 rerun: "
          f"{res['total_mismatches_bf16_vs_bf16_rerun']}; BF16 bit-repeatable on every prompt: {res['all_bf16_repeatable']}; "
          + ("every fused mismatch has a margin within 2 BF16 steps" if ok else "A FUSED MISMATCH HAS A LARGER MARGIN: see the json"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
