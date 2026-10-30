import torch
import einops

# Add this to pass unit test
from cs336_systems.flash_attention_triton import _flash_attention_backward


class FlashAttentionPyTorch(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, key, value, is_causal=False):
        tile_size_q = 16
        tile_size_k = 16

        query_tiled = einops.rearrange(query, "... (tile_count tile_size) dim_q -> ... tile_count tile_size dim_q", tile_size=tile_size_q)
        key_tiled = einops.rearrange(key, "... (tile_count tile_size) dim_k -> ... tile_count tile_size dim_k", tile_size=tile_size_k)
        value_tiled = einops.rearrange(value, "... (tile_count tile_size) dim_v -> ... tile_count tile_size dim_v", tile_size=tile_size_k)

        output = torch.empty_like(query_tiled)  # batch, tile_count, tile_size, dim
        output_l = torch.empty(query_tiled.shape[0:-1], dtype=query_tiled.dtype, device=query_tiled.device)  # batch, tile_count, tile_size

        batch_size, tile_count_q, _, hidden_dim = query_tiled.shape
        tile_count_k = key_tiled.shape[1]
        ctx.is_causal = is_causal

        for batch in range(batch_size):
            # loop over batches, as 1 tile can only process one batch
            for i in range(tile_count_q):
                query_tile = query_tiled[batch, i, :, :]
                o = torch.zeros_like(query_tile)  # b_q, dim
                l = torch.zeros((tile_size_q,), dtype=query_tile.dtype, device=query_tile.device)
                m = torch.full((tile_size_q,), float("-inf"), dtype=query_tile.dtype, device=query_tile.device)

                for j in range(tile_count_k):
                    key_tile = key_tiled[batch, j, :, :]
                    value_tile = value_tiled[batch, j, :, :]  # b_k dim

                    scores = einops.einsum(query_tile, key_tile, "tile_size_q dim, tile_size_k dim -> tile_size_q tile_size_k") * hidden_dim ** (-0.5)
                    row_max_scores = torch.max(scores, dim=-1)[0]  # size: b_q
                    m_new = torch.maximum(m, row_max_scores)  # size: b_q

                    p_tilde = (scores - m_new.unsqueeze(-1)).exp()  # size: b_q b_k
                    delta_exp = (m - m_new).exp()  # size: b_q
                    l_new = delta_exp * l + p_tilde.sum(-1)  # size: b_q
                    o_new = einops.einsum(delta_exp, o, "tile_size_q, tile_size_q dim -> tile_size_q dim") + p_tilde @ value_tile  # size: b_q dim

                    o, l, m = o_new, l_new, m_new

                o_tile = o / l.unsqueeze(-1)  # size: b_q, dim
                output[batch, i, :, :] = o_tile  # assign: b_q, dim to batch, num_q, b_q, dim
                l_tile = m + l.log()  # size: b_q
                output_l[batch, i, :] = l_tile

        result_output = einops.rearrange(output, "batch tile_count tile_size dim -> batch (tile_count tile_size) dim")
        result_l = einops.rearrange(output_l, "batch tile_count tile_size -> batch (tile_count tile_size)")

        ctx.save_for_backward(result_l, query, key, value, result_output)

        return result_output

    @staticmethod
    def backward(ctx, grad_output):
        # Add this to pass unit test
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
