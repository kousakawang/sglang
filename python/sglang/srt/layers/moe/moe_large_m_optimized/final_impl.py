"""Selected H20 MoE: persistent B-TMA GEMMs and valid-route activation quantization."""
import torch
import triton
from . import optimized as opt
from . import elementwise as ew
from . import sorted_elementwise as sw
from .persistent_tma_variant import launch_gemm

CONFIG = dict(BLOCK_SIZE_M=64,BLOCK_SIZE_N=64,BLOCK_SIZE_K=128,
              GROUP_SIZE_M=32,num_warps=4,num_stages=3)

def fused_experts(hidden,w1,w2,weights,ids,w1_scale,w2_scale,
                  config=None,down_config=None):
    config=CONFIG if config is None else config
    down_config=config if down_config is None else down_config
    num_ctas = 4 * torch.cuda.get_device_properties(hidden.device).multi_processor_count
    aligned=opt.moe_align_block_size(ids,config['BLOCK_SIZE_M'],w1.shape[0],ignore_invalid_expert=True)
    q1,s1=opt.sglang_per_token_group_quant_fp8(hidden,128)
    up=torch.empty((ids.numel(),w1.shape[1]),device=hidden.device,dtype=hidden.dtype)
    launch_gemm(q1,w1,up,s1,w1_scale,weights,ids,aligned,ids.shape[1],False,config,persistent_ctas=num_ctas)
    q2,s2=sw.fused_activation_quant(up,ids,aligned,8,8)
    down=torch.empty((ids.numel(),w2.shape[1]),device=hidden.device,dtype=hidden.dtype)
    launch_gemm(q2,w2,down,s2,w2_scale,weights,ids,aligned,1,True,down_config,persistent_ctas=num_ctas)
    with opt.use_symmetric_memory(opt.get_parallel().tp_group,disabled=not opt.is_allocation_symmetric()):
        out=torch.empty_like(hidden)
    ew._masked_combine_kernel[(hidden.shape[0],triton.cdiv(w2.shape[1],512))](
        down,ids,out,hidden.shape[0],ids.shape[1],w2.shape[1],1,512,num_warps=4)
    return out
