import torch
from torch import nn
import torch.nn.functional as F
# import triton
# import triton.language as tl

# from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache
from nanovllm.utils.context import get_context


# @triton.jit
# def store_kvcache_kernel(
#     key_ptr,
#     key_stride,
#     value_ptr,
#     value_stride,
#     k_cache_ptr,
#     v_cache_ptr,
#     slot_mapping_ptr,
#     D: tl.constexpr,
# ):
#     idx = tl.program_id(0)
#     slot = tl.load(slot_mapping_ptr + idx)
#     if slot == -1: return
#     key_offsets = idx * key_stride + tl.arange(0, D)
#     value_offsets = idx * value_stride + tl.arange(0, D)
#     key = tl.load(key_ptr + key_offsets)
#     value = tl.load(value_ptr + value_offsets)
#     cache_offsets = slot * D + tl.arange(0, D)
#     tl.store(k_cache_ptr + cache_offsets, key)
#     tl.store(v_cache_ptr + cache_offsets, value)
#
#
# def store_kvcache(key: torch.Tensor, value: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, slot_mapping: torch.Tensor):
#     N, num_heads, head_dim = key.shape
#     D = num_heads * head_dim
#     assert key.stride(-1) == 1 and value.stride(-1) == 1
#     assert key.stride(1) == head_dim and value.stride(1) == head_dim
#     assert k_cache.stride(1) == D and v_cache.stride(1) == D
#     assert slot_mapping.numel() == N
#     store_kvcache_kernel[(N,)](key, key.stride(0), value, value.stride(0), k_cache, v_cache, slot_mapping, D)


def store_kvcache(key: torch.Tensor, value: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, slot_mapping: torch.Tensor):
    mask = slot_mapping != -1
    slots = slot_mapping[mask].long()
    k_cache.view(-1, *k_cache.shape[2:])[slots] = key[mask]
    v_cache.view(-1, *v_cache.shape[2:])[slots] = value[mask]


def gather_kvcache(cache: torch.Tensor, block_table: torch.Tensor, seqlen: int):
    """Returns the first `seqlen` cached tokens of one sequence, shape (seqlen, num_kv_heads, head_dim)."""
    num_blocks = (seqlen + cache.size(1) - 1) // cache.size(1)
    return cache[block_table[:num_blocks].long()].flatten(0, 1)[:seqlen]


def sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float, mask: torch.Tensor | None):
    """Attention over (seq, heads, head_dim) inputs with grouped KV heads."""
    groups = q.size(-2) // k.size(-2)
    k = k.repeat_interleave(groups, dim=-2)
    v = v.repeat_interleave(groups, dim=-2)
    o = F.scaled_dot_product_attention(q.transpose(-3, -2), k.transpose(-3, -2), v.transpose(-3, -2), attn_mask=mask, scale=scale)
    return o.transpose(-3, -2)


class Attention(nn.Module):

    def __init__(
        self,
        num_heads,
        head_dim,
        scale,
        num_kv_heads,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = scale
        self.num_kv_heads = num_kv_heads
        self.k_cache = self.v_cache = torch.tensor([])

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
        context = get_context()
        k_cache, v_cache = self.k_cache, self.v_cache
        if k_cache.numel() and v_cache.numel():
            store_kvcache(k, v, k_cache, v_cache, context.slot_mapping)
        # if context.is_prefill:
        #     if context.block_tables is not None:    # prefix cache
        #         k, v = k_cache, v_cache
        #     o = flash_attn_varlen_func(q, k, v,
        #                                max_seqlen_q=context.max_seqlen_q, cu_seqlens_q=context.cu_seqlens_q,
        #                                max_seqlen_k=context.max_seqlen_k, cu_seqlens_k=context.cu_seqlens_k,
        #                                softmax_scale=self.scale, causal=True, block_table=context.block_tables)
        # else:    # decode
        #     o = flash_attn_with_kvcache(q.unsqueeze(1), k_cache, v_cache,
        #                                 cache_seqlens=context.context_lens, block_table=context.block_tables, 
        #                                 softmax_scale=self.scale, causal=True)
        # return o

        if context.is_prefill:
            cu_seqlens_q = context.cu_seqlens_q.tolist()
            cu_seqlens_k = context.cu_seqlens_k.tolist()
            outputs = []
            for i in range(len(cu_seqlens_q) - 1):
                q_i = q[cu_seqlens_q[i]:cu_seqlens_q[i + 1]]
                seqlen_q = q_i.size(0)
                seqlen_k = cu_seqlens_k[i + 1] - cu_seqlens_k[i]
                if context.block_tables is not None:    # prefix cache
                    k_i = gather_kvcache(k_cache, context.block_tables[i], seqlen_k)
                    v_i = gather_kvcache(v_cache, context.block_tables[i], seqlen_k)
                else:
                    k_i = k[cu_seqlens_k[i]:cu_seqlens_k[i + 1]]
                    v_i = v[cu_seqlens_k[i]:cu_seqlens_k[i + 1]]
                # Causal mask aligned to the last key, as in flash-attn.
                rows = torch.arange(seqlen_q, device=q.device).unsqueeze(1) + (seqlen_k - seqlen_q)
                cols = torch.arange(seqlen_k, device=q.device).unsqueeze(0)
                outputs.append(sdpa(q_i, k_i, v_i, self.scale, cols <= rows))
            o = torch.cat(outputs)
        else:    # decode
            block_tables = context.block_tables.long()
            batch_size = block_tables.size(0)
            k_all = k_cache[block_tables.clamp(min=0)].flatten(1, 2)
            v_all = v_cache[block_tables.clamp(min=0)].flatten(1, 2)
            cols = torch.arange(k_all.size(1), device=q.device).unsqueeze(0)
            mask = (cols < context.context_lens.unsqueeze(1)).view(batch_size, 1, 1, -1)
            o = sdpa(q.unsqueeze(1), k_all, v_all, self.scale, mask).squeeze(1)
        return o
