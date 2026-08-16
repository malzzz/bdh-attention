"""Gate fast-lane validation (P8_DESIGN §A1; perf_review items 1+3).

Run: PYTHONPATH=. python p7/test_gates.py   (GPU; under the .gpu.lock)

Asserts: (1) episode-draw semantics — n=256 is a superset of the P7 n=64
draw, gap_hi/long_tail actually select a different eval stage (O17);
(2) fast lane == original P7 loop under fp32, exact per-episode argmax
match, on a trained checkpoint, both BDH and ropegpt, compiled and eager,
default and non-default stage (fp32 compile reordering stayed below every
argmax margin on the swept checkpoints — results/p8/prereg/gate_dtype.md;
any future failure here is a numerics regression, not a tolerance to
widen); (3) speed smoke — bf16 fast lane > 2x over the P7 eager-fp32 loop
on GPU (review measured 3.85x mult-32).
"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from p7.data import V, eval_episodes
from p7.gates import GateRunner, clean_gate_ref
from p7.modeling import BDH, BDHConfig

sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "review"))
from gpt_rope import RoPEGPT, RoPEGPTConfig

RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "results/p7")
BDH_CKPT = f"{RES}/ckpt_bdh32d_f3_s0x.pt"
GPT_CKPT = f"{RES}/ckpt_ropegpt_f3_s0.pt"


def test_episode_semantics():
    """CPU: raised gate n stays comparable to P7 (same rng stream => the
    n=256 draw extends the n=64 draw); stage args reach eval_episodes."""
    for K in (1, 4):
        e64 = eval_episodes(777 + K, K, 64, pool="heldout")
        e256 = eval_episodes(777 + K, K, 256, pool="heldout")
        assert [e["ctx"] for e in e256[:64]] == [e["ctx"] for e in e64]
        assert [e["answer"] for e in e256[:64]] == [e["answer"] for e in e64]
    hard = eval_episodes(778, 1, 64, pool="heldout", gap_hi=8, long_tail=True)
    easy = eval_episodes(778, 1, 64, pool="heldout", gap_hi=0, long_tail=False)
    lh = sum(len(e["ctx"]) for e in hard)
    le = sum(len(e["ctx"]) for e in easy)
    assert le < lh, "gap_hi=0 stage did not shorten episodes"
    print(f"episode semantics OK: n=256 extends n=64; stage-0 ctx tokens "
          f"{le} < stage-8 {lh}")


def load_bdh():
    ck = torch.load(BDH_CKPT, map_location="cpu", weights_only=False)
    m = BDH(BDHConfig(**ck["cfg"])).cuda()
    m.load_state_dict(ck["model"])
    return m.eval()


def load_gpt():
    ck = torch.load(GPT_CKPT, map_location="cpu", weights_only=False)
    m = RoPEGPT(RoPEGPTConfig(**ck["cfg"])).cuda()
    m.load_state_dict(ck["model"])
    return m.eval()


def eq(model, is_bdh, runner, label, n=256, **stage):
    for K in (1, 4):
        rp, rg = clean_gate_ref(model, K, n=n, is_bdh=is_bdh, device="cuda",
                                return_preds=True, **stage)
        fp, fg = runner.preds(K, n=n, **stage)
        fp, fg = fp.tolist(), fg.tolist()
        assert fg == rg, f"{label} K={K}: gold mismatch"
        flips = sum(a != b for a, b in zip(rp, fp))
        em_r = sum(p == g for p, g in zip(rp, rg)) / n
        em_f = runner.gate(K, n=n, **stage)
        print(f"{label} K={K}: EM ref={em_r:.4f} fast={em_f:.4f} "
              f"pred flips={flips}/{n}")
        assert flips == 0, f"{label} K={K}: fp32 fast lane != original loop"
        assert abs(em_f - em_r) < 1e-9


def test_fp32_equality():
    m = load_bdh()
    eq(m, True, GateRunner(m, True, fp32=True, compile=True),
       "bdh32d_f3_s0x fp32-compiled")
    eq(m, True, GateRunner(m, True, fp32=True, compile=False),
       "bdh32d_f3_s0x fp32-eager", n=64)
    eq(m, True, GateRunner(m, True, fp32=True, compile=True),
       "bdh32d_f3_s0x fp32-compiled stage(2,False)", n=64,
       gap_hi=2, long_tail=False)
    del m
    torch.cuda.empty_cache()
    g = load_gpt()
    eq(g, False, GateRunner(g, False, fp32=True, compile=True),
       "ropegpt_f3_s0 fp32-compiled")


def test_speed_smoke():
    m = load_bdh()
    fast = GateRunner(m, True, fp32=False, compile=True)
    n, reps = 256, 5
    fast.gate(1, n=n); fast.gate(4, n=n)             # compile + cache warmup
    clean_gate_ref(m, 1, n=n, is_bdh=True, device="cuda")
    torch.cuda.synchronize(); t = time.time()
    for _ in range(reps):
        clean_gate_ref(m, 1, n=n, is_bdh=True, device="cuda")
        clean_gate_ref(m, 4, n=n, is_bdh=True, device="cuda")
    torch.cuda.synchronize(); dt_ref = (time.time() - t) / reps
    torch.cuda.synchronize(); t = time.time()
    for _ in range(reps):
        fast.gate(1, n=n); fast.gate(4, n=n)
    torch.cuda.synchronize(); dt_fast = (time.time() - t) / reps
    sp = dt_ref / dt_fast
    print(f"speed smoke n={n}: ref {dt_ref * 1000:.1f} ms/pair, "
          f"fast bf16 {dt_fast * 1000:.1f} ms/pair, {sp:.2f}x")
    assert sp > 2.0, "gate fast lane below 2x"


if __name__ == "__main__":
    test_episode_semantics()
    test_fp32_equality()
    test_speed_smoke()
    print("ALL GATE TESTS PASS")
