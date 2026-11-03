import triton
import triton.language as tl


@triton.jit
def flash_fwd_kernel(
    Q_ptr,
    K_ptr,
    V_ptr,
    O_ptr,
    L_ptr,
    stride_qb,
    stride_qq,
    stride_qd,
    stride_kb,
    stride_kk,
    stride_kd,
    stride_vb,
    stride_vk,
    stride_vd,
    stride_ob,
    stride_oq,
    stride_od,
    stride_lb,
    stride_lq,
    N_QUERIES,
    N_KEYS,
    scale,
    D: tl.constexpr,
    Q_TILE_SIZE: tl.constexpr,
    K_TILE_SIZE: tl.constexpr,
    is_causal: tl.constexpr,
):
    # Program indices
    query_tile_index = tl.program_id(0)
    batch_index = tl.program_id(1)
    # Offset each pointer with the corresponding batch index
    # multiplied with the batch stride for each tensor
    Q_block_ptr = tl.make_block_ptr(
        Q_ptr + batch_index * stride_qb,
        shape=(N_QUERIES, D),
        strides=(stride_qq, stride_qd),
        offsets=(query_tile_index * Q_TILE_SIZE, 0),
        block_shape=(Q_TILE_SIZE, D),
        order=(1, 0),
    )

    K_block_ptr = tl.make_block_ptr(
        K_ptr + batch_index * stride_kb,
        shape=(N_KEYS, D),
        strides=(stride_kk, stride_kd),
        offsets=(0, 0),
        block_shape=(K_TILE_SIZE, D),
        order=(1, 0),
    )

    V_block_ptr = tl.make_block_ptr(
        V_ptr + batch_index * stride_vb,
        shape=(N_KEYS, D),
        strides=(stride_vk, stride_vd),
        offsets=(0, 0),
        block_shape=(K_TILE_SIZE, D),
        order=(1, 0),
    )

    output_block_ptr = tl.make_block_ptr(
        O_ptr + batch_index * stride_ob,
        shape=(N_QUERIES, D),
        strides=(
            stride_oq,
            stride_od,
        ),
        offsets=(query_tile_index * Q_TILE_SIZE, 0),
        block_shape=(Q_TILE_SIZE, D),
        order=(1, 0),
    )

    l_block_ptr = tl.make_block_ptr(
        L_ptr + batch_index * stride_lb,
        shape=(N_QUERIES,),
        strides=(stride_lq,),
        offsets=(query_tile_index * Q_TILE_SIZE,),
        block_shape=(Q_TILE_SIZE,),
        order=(0,),
    )

    query_tile = tl.load(Q_block_ptr, boundary_check=(0, 1), padding_option="zero")  # q_tile_size, dim

    output = tl.zeros((Q_TILE_SIZE, D), dtype=tl.float32)  # q_tile_size, dim
    output_l = tl.zeros((Q_TILE_SIZE,), dtype=tl.float32)  # q_tile_size
    m = tl.full((Q_TILE_SIZE,), -float("inf"), dtype=tl.float32)  # q_tile_size

    query_indices = query_tile_index * Q_TILE_SIZE + tl.arange(0, Q_TILE_SIZE)  # q_tile_size

    for i in range(tl.cdiv(N_KEYS, K_TILE_SIZE)):
        key_tile = tl.load(K_block_ptr, boundary_check=(0, 1), padding_option="zero")  # k_tile_size, dim
        value_tile = tl.load(V_block_ptr, boundary_check=(0, 1), padding_option="zero")  # k_tile_size, dim

        key_indices = i * K_TILE_SIZE + tl.arange(0, K_TILE_SIZE)  # k_tile_size

        scores = tl.dot(query_tile, tl.trans(key_tile)) * scale  # q_tile_size, k_tile_size

        if is_causal:
            causal_mask = query_indices[:, None] >= key_indices[None, :]  # q_tile_size, k_tile_size
            scores = tl.where(causal_mask, scores, -1e6)

        row_max_scores = tl.max(scores, axis=1)  # q_tile_size
        m_new = tl.maximum(m, row_max_scores)  # q_tile_size

        p_tilde = (scores - m_new[:, None]).exp()  # size: b_q b_k
        delta_exp = (m - m_new).exp()  # size: b_q
        output_l = delta_exp * output_l + p_tilde.sum(-1)  # size: b_q
        output = delta_exp[:, None] * output
        dtype = value_tile.dtype
        p_tilde = p_tilde.to(dtype)
        output = tl.dot(p_tilde, value_tile, acc=output)  # size: b_q dim

        m = m_new

        K_block_ptr = K_block_ptr.advance((K_TILE_SIZE, 0))
        V_block_ptr = V_block_ptr.advance((K_TILE_SIZE, 0))

    output = output / output_l[:, None]
    output_l = output_l.log() + m

    output_dtype = query_tile.dtype
    output = output.to(output_dtype)

    tl.store(output_block_ptr, output, boundary_check=(0, 1))
    tl.store(l_block_ptr, output_l, boundary_check=(0,))
