import torch
import triton.language as tl
import triton
from einops import einsum

from cs336_systems.flash_attention_kernel import flash_fwd_kernel


@torch.compile
def _flash_attention_backward(query, key, value, output, output_l, grad_output, is_causal):
    causal_mask = None
    if is_causal:
        query_indices = torch.arange(query.shape[-2], device=query.device)
        key_indices = torch.arange(key.shape[-2], device=key.device)
        causal_mask = query_indices[:, None] >= key_indices[None, :]

    scale = query.shape[-1] ** (-0.5)

    D_tensor = (output.float() * grad_output.float()).sum(dim=-1)  # batch, seq_len_q
    score = einsum(query, key, "... seq_len_q dim, ... seq_len_k dim -> ... seq_len_q seq_len_k") * scale  # batch, seq_len_q, seq_len_k
    P_tensor = (score - output_l[..., None]).exp()  # batch, seq_len_q, seq_len_k - batch, seq_len_q, 1
    if is_causal:
        P_tensor = torch.where(causal_mask, P_tensor, 0.0)

    P_compute = P_tensor.to(grad_output.dtype)
    delta_v = einsum(P_compute, grad_output, "... seq_len_q seq_len_k, ... seq_len_q dim -> ... seq_len_k dim")
    delta_p = einsum(grad_output, value, "... seq_len_q dim, ... seq_len_k dim -> ... seq_len_q seq_len_k")
    delta_s = P_tensor * (delta_p.float() - D_tensor[..., None])  # batch, seq_len_q, seq_len_k
    if is_causal:
        delta_s = torch.where(causal_mask, delta_s, 0.0)

    delta_s_compute = delta_s.to(query.dtype)
    delta_q = delta_s_compute @ key * scale  # batch, seq_len_q, dim
    delta_k = einsum(delta_s_compute, query, "... seq_len_q seq_len_k, ... seq_len_q dim -> ... seq_len_k dim") * scale

    return delta_q, delta_k, delta_v


class FlashAttentionTriton(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, key, value, is_causal=False, q_tile_size=16, k_tile_size=16):
        assert len(query.shape) == 3 and key.shape[-1] == query.shape[-1], "Dimension mismatch"
        assert query.is_cuda and key.is_cuda and value.is_cuda, "Expected CUDA tensors"
        assert query.is_contiguous() and key.is_contiguous() and value.is_contiguous(), "Our pointer arithmetic will assume contiguous"

        batch, seq_len, dim = query.size()
        _, seq_len_k, _ = key.size()

        output = torch.empty_like(query)
        output_l = torch.empty(
            (
                batch,
                seq_len,
            ),
            device=query.device,
            dtype=torch.float32,
        )  # l stays in high precision

        ctx.is_causal = is_causal
        ctx.Q_TILE_SIZE = q_tile_size
        ctx.K_TILE_SIZE = k_tile_size

        flash_fwd_kernel[
            (
                triton.cdiv(seq_len, ctx.Q_TILE_SIZE),
                batch,
            )
        ](
            Q_ptr=query,
            K_ptr=key,
            V_ptr=value,
            O_ptr=output,
            L_ptr=output_l,
            stride_qb=query.stride(0),
            stride_qq=query.stride(1),
            stride_qd=query.stride(2),
            stride_kb=key.stride(0),
            stride_kk=key.stride(1),
            stride_kd=key.stride(2),
            stride_vb=value.stride(0),
            stride_vk=value.stride(1),
            stride_vd=value.stride(2),
            stride_ob=output.stride(0),
            stride_oq=output.stride(1),
            stride_od=output.stride(2),
            stride_lb=output_l.stride(0),
            stride_lq=output_l.stride(1),
            N_QUERIES=seq_len,
            N_KEYS=seq_len_k,
            scale=dim ** (-0.5),
            D=dim,
            Q_TILE_SIZE=ctx.Q_TILE_SIZE,
            K_TILE_SIZE=ctx.K_TILE_SIZE,
            is_causal=ctx.is_causal,
        )

        ctx.save_for_backward(output_l, query, key, value, output)

        return output

    @staticmethod
    def backward(ctx, grad_output):
        output_l, query, key, value, output = ctx.saved_tensors
        assert output.shape == grad_output.shape, "Gradient shape mismatch"  # batch, seq_len, dim

        delta_q, delta_k, delta_v = _flash_attention_backward(
            query,
            key,
            value,
            output,
            output_l,
            grad_output,
            ctx.is_causal,
        )

        return delta_q, delta_k, delta_v, None
