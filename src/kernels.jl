"""
Core 4D PagedAttention kernel for CPU.

Features:
  - Online softmax (single-pass, no full attention matrix materialization)
  - @turbo SIMD inner loops (LoopVectorization.jl)
  - @batch parallelism over sequences (Polyester.jl)
  - 128-byte padded thread accumulators (false sharing prevention)
  - Software prefetch ahead
  - Configurable double buffering
"""

"""
    KernelConfig

Configuration for cache-optimization techniques in the attention kernel.
"""
struct KernelConfig
    use_prefetch::Bool
    use_double_buffer::Bool
    use_turbo::Bool
end

const DEFAULT_CONFIG = KernelConfig(true, false, true)
const AGGRESSIVE_CONFIG = KernelConfig(true, true, true)
const NAIVE_CONFIG = KernelConfig(false, false, false)

"""
    PaddedAccumulator

Thread-local accumulator with 128-byte padding to prevent false sharing.
"""
struct PaddedAccumulator
    data::Vector{Float32}
    _pad::NTuple{16, UInt8}
end

function PaddedAccumulator(dim::Int)
    PaddedAccumulator(zeros(Float32, dim), ntuple(_ -> 0x00, Val(16)))
end

"""
    paged_attention_cpu!(O, Q, K_cache, V_cache, block_table, context_lengths, layer, scale; config)

Main PagedAttention kernel for CPU execution.

Arguments:
  O:                [head_dim * num_heads, num_sequences] output matrix
  Q:                [head_dim * num_heads, num_sequences] query matrix
  K_cache:          [head_dim, block_size, num_kv_heads, num_blocks, num_layers]
  V_cache:          [head_dim, block_size, num_kv_heads, num_blocks, num_layers]
  block_table:      [max_blocks_per_seq, num_sequences]
  context_lengths:  [num_sequences] valid token count per sequence
  layer:            current transformer layer index (1-based)
  scale:            1/sqrt(head_dim)
  config:           KernelConfig for technique selection
"""
function paged_attention_cpu!(
    O::Matrix{Float32},
    Q::Matrix{Float32},
    K_cache::Array{Float32, 5},
    V_cache::Array{Float32, 5},
    block_table::Matrix{Int32},
    context_lengths::Vector{Int32},
    layer::Int,
    scale::Float32;
    config::KernelConfig = DEFAULT_CONFIG,
)
    head_dim = size(K_cache, 1)
    block_size = size(K_cache, 2)
    num_kv_heads = size(K_cache, 3)

    num_heads = size(Q, 1) ÷ head_dim
    num_seqs = size(Q, 2)
    heads_per_kv = num_heads ÷ num_kv_heads

    @assert size(O) == size(Q)

    accs = [PaddedAccumulator(head_dim) for _ in 1:Threads.nthreads()]

    db_bufs = if config.use_double_buffer
        [DoubleBuffer(head_dim, block_size, num_kv_heads) for _ in 1:Threads.nthreads()]
    else
        nothing
    end

    @batch for s in 1:num_seqs
        tid = Threads.threadid()
        acc = accs[tid].data
        ctx_len = Int(context_lengths[s])
        num_blocks = cld(ctx_len, block_size)

        for h in 1:num_heads
            kv_h = (h - 1) ÷ heads_per_kv + 1
            fill!(acc, 0.0f0)

            if config.use_double_buffer && db_bufs !== nothing
                _kernel_double_buffer!(
                    acc, O, Q, K_cache, V_cache,
                    block_table, s, h, kv_h, ctx_len, num_blocks,
                    head_dim, block_size, num_kv_heads, layer, scale,
                    config.use_turbo, db_bufs[tid],
                )
            else
                _kernel_direct!(
                    acc, O, Q, K_cache, V_cache,
                    block_table, s, h, kv_h, ctx_len, num_blocks,
                    head_dim, block_size, num_kv_heads, layer, scale,
                    config.use_turbo, config.use_prefetch,
                )
            end
        end
    end
    return O
end

"""
Direct kernel path: access K/V cache directly with optional prefetch.
"""
function _kernel_direct!(
    acc::Vector{Float32},
    O::Matrix{Float32},
    Q::Matrix{Float32},
    K_cache::Array{Float32, 5},
    V_cache::Array{Float32, 5},
    block_table::Matrix{Int32},
    seq_idx::Int,
    head::Int,
    kv_head::Int,
    ctx_len::Int,
    num_blocks::Int,
    head_dim::Int,
    block_size::Int,
    num_kv_heads::Int,
    layer::Int,
    scale::Float32,
    use_turbo::Bool,
    use_prefetch::Bool,
)
    q_offset = (head - 1) * head_dim
    running_max = -Inf32
    running_sum = 0.0f0

    for b in 1:num_blocks
        phys = block_table[b, seq_idx]
        tokens_in_block = min(block_size, ctx_len - (b - 1) * block_size)

        for t in 1:tokens_in_block
            score = 0.0f0
            if use_turbo
                @turbo for d in 1:head_dim
                    score += Q[q_offset + d, seq_idx] * K_cache[d, t, kv_head, phys, layer]
                end
            else
                @simd ivdep for d in 1:head_dim
                    @inbounds score += Q[q_offset + d, seq_idx] * K_cache[d, t, kv_head, phys, layer]
                end
            end
            score *= scale

            if score > running_max
                old_max = running_max
                running_max = score
                correction = exp(old_max - running_max)
                running_sum = running_sum * correction + 1.0f0
                if use_turbo
                    @turbo for d in 1:head_dim
                        acc[d] *= correction
                    end
                else
                    @simd ivdep for d in 1:head_dim
                        @inbounds acc[d] *= correction
                    end
                end
            else
                running_sum += exp(score - running_max)
            end

            attn_weight = exp(score - running_max)
            if use_turbo
                @turbo for d in 1:head_dim
                    acc[d] += attn_weight * V_cache[d, t, kv_head, phys, layer]
                end
            else
                @simd ivdep for d in 1:head_dim
                    @inbounds acc[d] += attn_weight * V_cache[d, t, kv_head, phys, layer]
                end
            end
        end

        if use_prefetch && b < num_blocks
            next_phys = block_table[b + 1, seq_idx]
            prefetch_block!(K_cache, V_cache, next_phys, layer)
        end
    end

    inv_sum = 1.0f0 / (running_sum + 1.0f-30)
    if use_turbo
        @turbo for d in 1:head_dim
            O[q_offset + d, seq_idx] = acc[d] * inv_sum
        end
    else
        @simd ivdep for d in 1:head_dim
            @inbounds O[q_offset + d, seq_idx] = acc[d] * inv_sum
        end
    end
    return nothing
end

"""
Double-buffer kernel path: compute from one buffer while prefetching into the other.
"""
function _kernel_double_buffer!(
    acc::Vector{Float32},
    O::Matrix{Float32},
    Q::Matrix{Float32},
    K_cache::Array{Float32, 5},
    V_cache::Array{Float32, 5},
    block_table::Matrix{Int32},
    seq_idx::Int,
    head::Int,
    kv_head::Int,
    ctx_len::Int,
    num_blocks::Int,
    head_dim::Int,
    block_size::Int,
    num_kv_heads::Int,
    layer::Int,
    scale::Float32,
    use_turbo::Bool,
    db::DoubleBuffer,
)
    q_offset = (head - 1) * head_dim
    running_max = -Inf32
    running_sum = 0.0f0

    phys_1 = block_table[1, seq_idx]
    if db.active[]
        load_k_block!(db.k_buf_a, K_cache, phys_1, layer, head_dim, block_size, num_kv_heads)
        load_v_block!(db.v_buf_a, V_cache, phys_1, layer, head_dim, block_size, num_kv_heads)
    else
        load_k_block!(db.k_buf_b, K_cache, phys_1, layer, head_dim, block_size, num_kv_heads)
        load_v_block!(db.v_buf_b, V_cache, phys_1, layer, head_dim, block_size, num_kv_heads)
    end

    for b in 1:num_blocks
        k_buf = db.active[] ? db.k_buf_a : db.k_buf_b
        v_buf = db.active[] ? db.v_buf_a : db.v_buf_b

        k_head = get_k_view(k_buf, kv_head, block_size, head_dim)
        v_head = get_v_view(v_buf, kv_head, block_size, head_dim)

        tokens_in_block = min(block_size, ctx_len - (b - 1) * block_size)

        for t in 1:tokens_in_block
            score = 0.0f0
            if use_turbo
                @turbo for d in 1:head_dim
                    score += Q[q_offset + d, seq_idx] * k_head[d, t]
                end
            else
                @simd ivdep for d in 1:head_dim
                    @inbounds score += Q[q_offset + d, seq_idx] * k_head[d, t]
                end
            end
            score *= scale

            if score > running_max
                old_max = running_max
                running_max = score
                correction = exp(old_max - running_max)
                running_sum = running_sum * correction + 1.0f0
                if use_turbo
                    @turbo for d in 1:head_dim
                        acc[d] *= correction
                    end
                else
                    @simd ivdep for d in 1:head_dim
                        @inbounds acc[d] *= correction
                    end
                end
            else
                running_sum += exp(score - running_max)
            end

            attn_weight = exp(score - running_max)
            if use_turbo
                @turbo for d in 1:head_dim
                    acc[d] += attn_weight * v_head[d, t]
                end
            else
                @simd ivdep for d in 1:head_dim
                    @inbounds acc[d] += attn_weight * v_head[d, t]
                end
            end
        end

        if b < num_blocks
            next_phys = block_table[b + 1, seq_idx]
            if db.active[]
                load_k_block!(db.k_buf_b, K_cache, next_phys, layer, head_dim, block_size, num_kv_heads)
                load_v_block!(db.v_buf_b, V_cache, next_phys, layer, head_dim, block_size, num_kv_heads)
            else
                load_k_block!(db.k_buf_a, K_cache, next_phys, layer, head_dim, block_size, num_kv_heads)
                load_v_block!(db.v_buf_a, V_cache, next_phys, layer, head_dim, block_size, num_kv_heads)
            end
            db.active[] = !db.active[]
        end
    end

    inv_sum = 1.0f0 / (running_sum + 1.0f-30)
    if use_turbo
        @turbo for d in 1:head_dim
            O[q_offset + d, seq_idx] = acc[d] * inv_sum
        end
    else
        @simd ivdep for d in 1:head_dim
            @inbounds O[q_offset + d, seq_idx] = acc[d] * inv_sum
        end
    end
    return nothing
end
