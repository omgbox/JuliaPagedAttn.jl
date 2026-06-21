"""
Cache layout and slot mapping for unified K/V blocks.

Physical block layout:
  K block: [head_dim, block_size, num_kv_heads]
  V block: [head_dim, block_size, num_kv_heads]
  Both stored in the same physical block, accessed via the same block ID.

Cache tensor shapes (5D):
  K_cache: [head_dim, block_size, num_kv_heads, num_blocks, num_layers]
  V_cache: [head_dim, block_size, num_kv_heads, num_blocks, num_layers]
"""

const CACHE_LINE_BYTES = 64
const FLOAT32_BYTES = 4

"""
    PagedEngine

Top-level container holding all paged attention state.
"""
struct PagedEngine
    head_dim::Int32
    num_heads::Int32
    num_kv_heads::Int32
    max_seq_len::Int32
    num_layers::Int32
    heads_per_kv::Int32
    scale::Float32
    block_manager::UnifiedCacheManager
    K_cache::Array{Float32, 5}
    V_cache::Array{Float32, 5}
    block_table::Matrix{Int32}
    context_lengths::Vector{Int32}
end

function PagedEngine(
    head_dim::Integer,
    num_heads::Integer,
    num_kv_heads::Integer,
    max_seq_len::Integer,
    num_layers::Integer,
    block_size::Integer,
    num_blocks::Integer,
    max_sequences::Integer,
)
    @assert num_heads >= num_kv_heads
    @assert num_heads % num_kv_heads == 0

    heads_per_kv = num_heads ÷ num_kv_heads
    scale = Float32(1.0 / sqrt(Float64(head_dim)))

    mgr = UnifiedCacheManager(block_size, num_blocks)

    K_cache = zeros(Float32, head_dim, block_size, num_kv_heads, num_blocks, num_layers)
    V_cache = zeros(Float32, head_dim, block_size, num_kv_heads, num_blocks, num_layers)

    block_table = zeros(Int32, cld(max_seq_len, block_size), max_sequences)
    context_lengths = zeros(Int32, max_sequences)

    PagedEngine(
        Int32(head_dim),
        Int32(num_heads),
        Int32(num_kv_heads),
        Int32(max_seq_len),
        Int32(num_layers),
        Int32(heads_per_kv),
        scale,
        mgr,
        K_cache,
        V_cache,
        block_table,
        context_lengths,
    )
end

"""
    compute_slot(pos, block_size, block_table_row) -> (physical_block, offset)

Convert a token position to a (physical_block, slot_within_block) pair.
"""
function compute_slot(pos::Int, block_size::Int, block_table_row::AbstractVector{Int32})
    block_idx = (pos - 1) ÷ block_size + 1
    offset = (pos - 1) % block_size + 1
    physical = block_table_row[block_idx]
    return physical, offset
end

"""
    write_kv_cache!(engine, K_new, V_new, seq_idx, start_pos, layer)

Write new K/V projections into the paged cache for a sequence.

Arguments:
  K_new: [head_dim, num_kv_heads, num_new_tokens]
  V_new: [head_dim, num_kv_heads, num_new_tokens]
  seq_idx: sequence index in the batch
  start_pos: first token position to write (1-based)
  layer: transformer layer index
"""
function write_kv_cache!(
    engine::PagedEngine,
    K_new::Array{Float32, 3},
    V_new::Array{Float32, 3},
    seq_idx::Int,
    start_pos::Int,
    layer::Int,
)
    head_dim = Int(engine.head_dim)
    block_size = Int(engine.block_manager.block_size)
    num_kv_heads = Int(engine.num_kv_heads)
    num_new = size(K_new, 3)

    for i in 1:num_new
        pos = start_pos + i - 1
        phys, offset = compute_slot(pos, block_size, @view engine.block_table[:, seq_idx])
        @turbo for d in 1:head_dim, h in 1:num_kv_heads
            engine.K_cache[d, offset, h, phys, layer] = K_new[d, h, i]
            engine.V_cache[d, offset, h, phys, layer] = V_new[d, h, i]
        end
    end
    return nothing
end

"""
    allocate_seq_blocks!(engine, seq_idx, context_len) -> Vector{Int32}

Allocate blocks for a new sequence and populate the block table.
Returns the allocated block IDs.
"""
function allocate_seq_blocks!(
    engine::PagedEngine,
    seq_idx::Int,
    context_len::Int,
)::Vector{Int32}
    block_size = Int(engine.block_manager.block_size)
    num_blocks_needed = cld(context_len, block_size)
    allocated = allocate_blocks!(engine.block_manager, num_blocks_needed)

    for b in 1:num_blocks_needed
        engine.block_table[b, seq_idx] = allocated[b]
    end
    engine.context_lengths[seq_idx] = Int32(context_len)

    return allocated
end

"""
    free_seq_blocks!(engine, seq_idx)

Free all blocks allocated to a sequence.
"""
function free_seq_blocks!(engine::PagedEngine, seq_idx::Int)
    block_size = Int(engine.block_manager.block_size)
    ctx_len = Int(engine.context_lengths[seq_idx])
    num_blocks = cld(ctx_len, block_size)

    block_ids = Vector{Int32}(undef, num_blocks)
    for b in 1:num_blocks
        block_ids[b] = engine.block_table[b, seq_idx]
        engine.block_table[b, seq_idx] = 0
    end
    engine.context_lengths[seq_idx] = 0

    free_blocks!(engine.block_manager, block_ids)
    return nothing
end

"""
    free_all_blocks!(engine)

Free all blocks for all sequences. Used for conversation reset.
"""
function free_all_blocks!(engine::PagedEngine)
    max_seqs = size(engine.block_table, 2)
    for i in 1:max_seqs
        if engine.context_lengths[i] > 0
            free_seq_blocks!(engine, i)
        end
    end
    return nothing
end
