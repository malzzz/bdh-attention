"""Candidate 4: save() with unconditional reload+assert vs verify-once
atomic save. CPU + NVMe only."""
import os, time, statistics, torch

SC = os.path.dirname(os.path.abspath(__file__))
RES = "/data/alchemical-rabbit/bdh-attention/results/p7"

for tag, path in [("mult32", f"{RES}/ckpt_bdh32d_f3_s0x.pt"),
                  ("mult128", f"{RES}/ckpt_bdh128d_f3_s0.pt")]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    payload = {"model": ck["model"], "cfg": ck["cfg"], "args": ck.get("args"),
               "git": ck.get("git"), "step": 0,
               "n_params": ck.get("n_params")}
    p = os.path.join(SC, f"save_test_{tag}.pt")
    sz = os.path.getsize(path) / 1e6

    def save_current():          # today's save(): write + full reload + assert
        torch.save(payload, p)
        back = torch.load(p, map_location="cpu", weights_only=False)
        assert back["cfg"] == ck["cfg"], "config round-trip failed"

    def save_new():              # patch: atomic write, no reload
        torch.save(payload, p + ".tmp")
        os.replace(p + ".tmp", p)

    def reload_only():
        back = torch.load(p, map_location="cpu", weights_only=False)
        assert back["cfg"] == ck["cfg"]

    for f in (save_current, save_new):
        f(); f()                 # warmup
    ts_cur, ts_new, ts_rd = [], [], []
    for _ in range(20):
        t = time.time(); save_current(); ts_cur.append(time.time() - t)
        t = time.time(); save_new(); ts_new.append(time.time() - t)
        t = time.time(); reload_only(); ts_rd.append(time.time() - t)
    mc, mn, mr = (statistics.median(x) * 1000 for x in (ts_cur, ts_new, ts_rd))
    print(f"{tag} ({sz:.0f} MB): current save+reload {mc:.1f} ms | "
          f"atomic no-reload {mn:.1f} ms | reload alone {mr:.1f} ms | "
          f"saved per ckpt {mc-mn:.1f} ms", flush=True)
    os.remove(p)
