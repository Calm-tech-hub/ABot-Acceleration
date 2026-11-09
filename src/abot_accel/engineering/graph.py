"""Exact-arithmetic steady-state full-frame CUDA graph for fixed-shape paged ABot.

No parameter changes. Native execution handles startup. Chronological page table,
post-RoPE KV, frame-specific frequencies and all camera recurrent state are carried
through; only host launch scheduling changes. Single stream / one sequence only.
"""
import time
import torch
import triton
import triton.language as tl
from torch.utils._pytree import tree_map

@triton.jit
def write_page(K,V,C,PID,N:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B);pid=tl.load(PID)
    k=tl.load(K+i,i<N,other=0);v=tl.load(V+i,i<N,other=0)
    tl.store(C+pid*2*N+i,k,i<N);tl.store(C+pid*2*N+N+i,v,i<N)

class FullFrameGraph:
    def __init__(self,m,start=None):
        self.m=m;self.start=max(12,m.camera_head.rot_correction.kernel_size+1) if start is None else start;self.enabled=True;self.capturing=False;self.graph=None
        self.original=m._forward_frame_paged;m._forward_frame_paged=self
        self.freq_original=m.rope3d_embed.forward
        def frequencies(*a,**kw):
            return self.freq if self.capturing else self.freq_original(*a,**kw)
        m.rope3d_embed.forward=frequencies
        self.capture_seconds=0

    def prepare_manager(self):
        import flashinfer
        g=self.m._paged_manager
        assert g.ka==0 and g.n_summary==0 and g.W==12 and not g.force_fp32
        self.manager=g;self.old_append=g.append_frame;self.old_compute=g.compute_attention
        def append(layer,k,v):
            if not self.capturing:return self.old_append(layer,k,v)
            write_page[(triton.cdiv(k.numel(),256),)](k,v,g.kv_caches[layer],self.pid,k.numel(),256)
        def compute(layer,q):
            if not self.capturing:return self.old_compute(layer,q)
            return self.wrapper.run(q=q,paged_kv_cache=g.kv_caches[layer])
        g.append_frame=append;g.compute_attention=compute
        self.workspace=torch.empty_like(g.workspace_buffer)
        # Ordinary FA2 planning, once, with stable pointer inputs: exactly the same
        # numerical plan as native 12-page attention. No planning during capture.
        self.wrapper=flashinfer.BatchPrefillWithPagedKVCacheWrapper(self.workspace,kv_layout='NHD',backend='fa2')
        self.indices=torch.empty(12,dtype=torch.int32,device='cuda')
        self.pid=torch.empty((),dtype=torch.int32,device='cuda')
        self.tables=torch.tensor([[g._recyc_id_hi-1-(j%12) for j in range(i-11,i+1)] for i in range(12,24)],device='cuda',dtype=torch.int32)
        self.pids=torch.tensor([g._recyc_id_hi-1-i for i in range(12)],device='cuda',dtype=torch.int32)
        self.indices.copy_(self.tables[0])
        self.wrapper.plan(g._qo_indptr,torch.tensor([0,12],dtype=torch.int32,device='cuda'),self.indices,
            torch.tensor([g.page_size],dtype=torch.int32,device='cuda'),num_qo_heads=g.num_heads,
            num_kv_heads=g.num_heads,head_dim_qk=g.head_dim,page_size=g.page_size,causal=False,
            pos_encoding_mode='NONE',q_data_type=g.storage_dtype)

    def __call__(self,frame,*,frame_idx,ref_hidden,camera_state):
        if not self.enabled or frame_idx<self.start:
            return self.original(frame,frame_idx=frame_idx,ref_hidden=ref_hidden,camera_state=camera_state)
        assert ref_hidden is None and not self.m.use_global_points
        if self.graph is None:self.prepare_manager()
        assert self.m._paged_manager is self.manager,'Reinstall graph after replacing manager'
        H,W=frame.shape[-2:]
        freq=self.freq_original(1,H//14,W//14,self.m.patch_start_idx,frame.device,f_start=frame_idx,f_end=frame_idx+1)
        self.indices.copy_(self.tables[frame_idx%12]);self.pid.copy_(self.pids[frame_idx%12])
        if self.graph is None:
            began=time.perf_counter()
            # Check original allocator matches our chronological cyclic addressing.
            for l in range(len(self.m.decoder)//2):
                if 2*l+1 not in self.m.removed_blocks:
                    expected=[self.manager._recyc_id_hi-1-(j%12) for j in range(frame_idx-12,frame_idx)]
                    assert list(self.manager.window_pages[l])==expected
            self.frame=frame.clone();self.freq=freq.clone()
            self.state=tree_map(lambda t:t.clone(),camera_state)
            self.capturing=True
            stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):self.original(self.frame,frame_idx=frame_idx,ref_hidden=None,camera_state=self.state)
            torch.cuda.current_stream().wait_stream(stream)
            self.graph=torch.cuda.CUDAGraph()
            with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
                with torch.cuda.graph(self.graph):
                    self.result=self.original(self.frame,frame_idx=frame_idx,ref_hidden=None,camera_state=self.state)
            self.capturing=False
            self.capture_seconds=time.perf_counter()-began
        self.frame.copy_(frame);self.freq.copy_(freq)
        def copy(d,s):
            assert d.shape==s.shape and d.dtype==s.dtype
            d.copy_(s);return d
        tree_map(copy,self.state,camera_state)
        self.graph.replay()
        # Maintain native public page bookkeeping as well as GPU contents, so a
        # later native frame and stats/reset calls observe the correct history.
        for layer in range(self.manager.num_layers):
            if 2*layer+1 in self.m.removed_blocks:continue
            pages=self.manager.window_pages[layer]
            self.manager.free_recyclable[layer].append(pages.popleft())
            pid=self.manager.free_recyclable[layer].pop()
            assert pid==self.manager._recyc_id_hi-1-frame_idx%12
            pages.append(pid);self.manager.frame_count[layer]=frame_idx+1
        self.manager._plan_step_id+=1
        # Caller can retain any output across frames. Never expose overwritten buffers.
        return tree_map(lambda t:t.clone() if isinstance(t,torch.Tensor) else t,self.result)
