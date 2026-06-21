"""
UnifiedCacheManager: Thread-safe block allocator for unified K/V cache blocks.

Manages a pool of physical block IDs with reference counting for CoW support.
K and V for the same token are stored in the same block — one block table, one pool, one lock.
"""
mutable struct UnifiedCacheManager
    block_size::Int32
    num_blocks::Int32
    free_pool::Vector{Int32}
    ref_counts::Vector{Int32}
    lock::ReentrantLock
    block_sizes::Vector{Int32}
end

function UnifiedCacheManager(block_size::Integer, num_blocks::Integer;
                              block_sizes::Vector{<:Integer}=Int32[8, 16, 32])
    free_pool = collect(Int32, 1:num_blocks)
    ref_counts = zeros(Int32, num_blocks)
    UnifiedCacheManager(
        Int32(block_size),
        Int32(num_blocks),
        free_pool,
        ref_counts,
        ReentrantLock(),
        Int32.(block_sizes)
    )
end

"""
    allocate_blocks!(mgr, count) -> Vector{Int32}

Thread-safe allocation of `count` physical block IDs from the pool.
Each allocated block gets refcount = 1.
"""
function allocate_blocks!(mgr::UnifiedCacheManager, count::Integer)::Vector{Int32}
    lock(mgr.lock) do
        if length(mgr.free_pool) < count
            error("Out of Memory: cache block pool exhausted (need $count, have $(length(mgr.free_pool))).")
        end
        allocated = Vector{Int32}(undef, count)
        for i in 1:count
            block_id = pop!(mgr.free_pool)
            mgr.ref_counts[block_id] = 1
            allocated[i] = block_id
        end
        return allocated
    end
end

"""
    free_blocks!(mgr, block_ids)

Thread-safe deallocation. Decrements refcount for each block.
Blocks with refcount reaching 0 are returned to the free pool.
"""
function free_blocks!(mgr::UnifiedCacheManager, block_ids::AbstractVector{Int32})
    lock(mgr.lock) do
        for id in block_ids
            mgr.ref_counts[id] -= 1
            if mgr.ref_counts[id] == 0
                push!(mgr.free_pool, id)
            end
        end
    end
    return nothing
end

"""
    cow_fork!(mgr, block_id) -> Int32

Copy-on-Write fork of a physical block.
- If refcount == 1: no copy needed, return the original block_id.
- If refcount > 1: allocate a new block, copy data (caller must do the copy),
  decrement old refcount, return new block_id.

The caller is responsible for copying the actual K/V data between blocks.
"""
function cow_fork!(mgr::UnifiedCacheManager, block_id::Int32)::Int32
    lock(mgr.lock) do
        if mgr.ref_counts[block_id] == 1
            return block_id
        end
        # Refcount > 1: need to fork
        if length(mgr.free_pool) == 0
            error("Out of Memory: CoW fork failed, no free blocks available.")
        end
        new_block_id = pop!(mgr.free_pool)
        mgr.ref_counts[new_block_id] = 1
        mgr.ref_counts[block_id] -= 1
        return new_block_id
    end
end

"""
    copy_block_data!(K_cache, V_cache, src_block, dst_block, layer, head_dim, block_size, num_kv_heads)

Copy K and V data from src_block to dst_block using SIMD-optimized loops.
Called by the CoW mechanism after cow_fork! allocates a new block.
"""
function copy_block_data!(
    K_cache::Array{Float32, 5},
    V_cache::Array{Float32, 5},
    src_block::Int32,
    dst_block::Int32,
    layer::Int,
    head_dim::Int,
    block_size::Int,
    num_kv_heads::Int
)
    @turbo for d in 1:head_dim, t in 1:block_size, h in 1:num_kv_heads
        K_cache[d, t, h, dst_block, layer] = K_cache[d, t, h, src_block, layer]
        V_cache[d, t, h, dst_block, layer] = V_cache[d, t, h, src_block, layer]
    end
    return nothing
end

"""
    ref_count(mgr, block_id) -> Int32

Return the current reference count of a block.
Must be called while holding the lock or in a single-threaded context.
"""
function ref_count(mgr::UnifiedCacheManager, block_id::Int32)::Int32
    return mgr.ref_counts[block_id]
end

"""
    free_block_count(mgr) -> Int

Return the number of currently available blocks.
"""
function free_block_count(mgr::UnifiedCacheManager)::Int
    lock(mgr.lock) do
        return length(mgr.free_pool)
    end
end

"""
    choose_block_size(context_len::Int, block_sizes::Vector{Int32}) -> Int32

Adaptive block size selection based on context length.
Short contexts → small blocks (less fragmentation).
Long contexts → large blocks (fewer indirections).
"""
function choose_block_size(context_len::Int, block_sizes::Vector{Int32}=Int32[8, 16, 32])::Int32
    if context_len <= 128
        return block_sizes[1]
    elseif context_len <= 2048
        return min(block_sizes[2], block_sizes[end])
    else
        return block_sizes[end]
    end
end
