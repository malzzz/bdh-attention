import torch, math, time, torch.nn.functional as F
from p7.data import V
from p7.modeling import BDH, BDHConfig, rope_cs
torch.manual_seed(0)
B,T,D,nh,mult = 16,512,256,8,32
cfg=BDHConfig(n_layer=6,n_embd=D,n_head=nh,mlp_internal_dim_multiplier=mult,vocab_size=V.size)
m=BDH(cfg).cuda(); N=m.N
gate=torch.nn.Parameter(torch.zeros(nh,D,device="cuda").normal_(std=0.02))
idx=torch.randint(2,V.size,(B,T),device="cuda")
r=(torch.arange(0,T,device="cuda").view(1,1,-1,1).to(m.freqs.dtype)*m.freqs)
ph=(r%1)*(2*math.pi); cos,sin=torch.cos(ph),torch.sin(ph)
mask=~torch.tril(torch.ones(T,T,device="cuda",dtype=torch.bool),diagonal=-1)

def level_delta(x_seq, C=64, norm_k=True):
    """Chunked delta-rule level (DeltaNet WY form), BDH shapes."""
    Bq=x_seq.shape[0]
    xs=F.relu(torch.einsum("btd,hdn->bhtn",x_seq,m.encoder))
    K=rope_cs(cos,sin,xs)
    if norm_k: K=K/ (K.float().norm(dim=-1,keepdim=True)+1e-6)
    beta=torch.sigmoid(torch.einsum("btd,hd->bht",x_seq,gate))
    Vv=x_seq.unsqueeze(1).expand(-1,nh,-1,-1)
    Vv=torch.cat([Vv,torch.ones_like(Vv[...,:1])],dim=-1)  # denom column
    S=torch.zeros(Bq,nh,N,D+1,device=x_seq.device,dtype=torch.float32)
    outs=[]
    NT=T//C
    eye=torch.eye(C,device=x_seq.device)
    for i in range(NT):
        k=K[:,:,i*C:(i+1)*C,:].float(); v=Vv[:,:,i*C:(i+1)*C,:].float()
        b=beta[:,:,i*C:(i+1)*C].float()
        A=torch.tril(torch.matmul(b.unsqueeze(-1)*k,k.transpose(-1,-2)),-1)
        Tm=torch.linalg.solve_triangular(eye+A,torch.diag_embed(b),upper=False)
        W=torch.matmul(Tm,k); U=torch.matmul(Tm,v)
        Ue=U-torch.matmul(W,S)
        o=torch.matmul(k,S)+torch.matmul(torch.tril(torch.matmul(k,k.transpose(-1,-2)),-1),Ue)
        S=S+torch.matmul(k.transpose(-1,-2),Ue)
        outs.append(o)
    o=torch.cat(outs,2)
    out=o[...,:D]/(o[...,D:]+cfg.eps)
    yk=m.ln(out.to(x_seq.dtype)); ys=F.relu(yk@m.encoder_v); xy=xs*ys
    y=m.ln(xy.transpose(1,2).reshape(Bq,1,T,nh*N)@m.decoder)
    return m.ln(x_seq+y.squeeze(1))

def run(fn,label,L=6):
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    def step():
        m.zero_grad(); 
        with torch.amp.autocast("cuda",dtype=torch.bfloat16):
            x=m.ln(m.embed(idx))
            for _ in range(L): x=fn(x)
            loss=m.lm_head(x).float().pow(2).mean()
        loss.backward()
    for _ in range(2): step()
    torch.cuda.synchronize(); t=time.time()
    for _ in range(5): step()
    torch.cuda.synchronize(); dt=(time.time()-t)/5
    print(f"{label:38s} {dt*1000:8.1f} ms/step  {1/dt:6.2f} it/s  peak {torch.cuda.max_memory_allocated()/1e9:5.2f} GB")
    return dt

d0=run(lambda x: m._level_fast(x,cos,sin,mask), "baseline _level_fast (cumsum/single-chunk)")
for C in (32,64,128):
    try:
        d=run(lambda x,C=C: level_delta(x,C), f"delta chunked C={C} (normed k)")
        print(f"    -> {d/d0:.2f}x slower than baseline")
    except RuntimeError as e:
        print(f"delta C={C}: {type(e).__name__}: {str(e)[:120]}")
