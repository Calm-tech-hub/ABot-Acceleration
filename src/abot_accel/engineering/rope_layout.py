"""Same rounded RoPE arithmetic, stored directly in FlashInfer NHD layout."""
import torch,triton
import triton.language as tl
@triton.jit
def rope_nhd(X,F,Y,N:tl.constexpr,H:tl.constexpr,T:tl.constexpr,D:tl.constexpr,S0:tl.constexpr,S1:tl.constexpr,S2:tl.constexpr,S3:tl.constexpr,FT:tl.constexpr,FD:tl.constexpr,BLOCK:tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK);valid=i<N
    half=D//2;d=i%half;t=(i//half)%T;h=(i//(half*T))%H;b=i//(half*T*H)
    off=b*S0+h*S1+t*S2+2*d*S3
    a=tl.load(X+off,valid,other=0).to(tl.float32);z=tl.load(X+off+S3,valid,other=0).to(tl.float32)
    c=tl.load(F+t*FT+d*FD,valid,other=0).to(tl.bfloat16).to(tl.float32);s=tl.load(F+t*FT+d*FD+1,valid,other=0).to(tl.bfloat16).to(tl.float32)
    ac=(a*c).to(tl.bfloat16).to(tl.float32);zs=(z*s).to(tl.bfloat16).to(tl.float32)
    ass=(a*s).to(tl.bfloat16).to(tl.float32);zc=(z*c).to(tl.bfloat16).to(tl.float32)
    out=((b*T+t)*H+h)*D+2*d
    tl.store(Y+out,ac-zs,valid);tl.store(Y+out+1,ass+zc,valid)
def fused(x,freqs):
    assert x.dtype==torch.bfloat16 and x.ndim==4
    # RoPE frequencies are complex128. Older Triton cannot lower fp64 -> bf16.
    # Match native apply_rotary_emb: round cos/sin to x.dtype using PyTorch,
    # then let Triton load BF16. Avoid fp64 -> fp32 -> bf16 double rounding.
    b,h,t,d=x.shape;f=torch.view_as_real(freqs).reshape(t,d//2,2).to(x.dtype)
    y=torch.empty((b,t,h,d),device=x.device,dtype=x.dtype);n=b*h*t*d//2
    rope_nhd[(triton.cdiv(n,256),)](x,f,y,n,h,t,d,*x.stride(),*f.stride()[:2],256,enable_fp_fusion=False)
    return y.permute(0,2,1,3)
