"""
Prefetch scheduling and double-buffer management for PagedAttention.

These helpers overlap compute of the current block with memory fetch of the next block,
hiding RAM latency on CPU.
"""

"""
    prefetch_block!(K_cache, V_cache, block_id, layer)

Pull the first cache lines of a K/V block into L2 by touching the first elements.
On most CPUs, accessing the first element of a 64-byte cache line pulls the entire line.
"""
function prefetch_block!(
    K_cache::Array{Float32, 5},
    V_cache::Array{Float32, 5},
    block_id::Int32,
    layer::Int,
)
    @inbounds _ = K_cache[1, 1, 1, block_id, layer]
    @inbounds _ = V_cache[1, 1, 1, block_id, layer]
    return nothing
end

"""
    DoubleBuffer

Holds two pre-allocated buffers for overlapping compute with memory fetch.
"""
struct DoubleBuffer
    k_buf_a::Vector{Float32}
    k_buf_b::Vector{Float32}
    v_buf_a::Vector{Float32}
    v_buf_b::Vector{Float32}
    active::Base.RefValue{Bool}
end

function DoubleBuffer(head_dim::Int, block_size::Int, num_kv_heads::Int)
    elems = head_dim * block_size * num_kv_heads
    DoubleBuffer(
        Vector{Float32}(undef, elems),
        Vector{Float32}(undef, elems),
        Vector{Float32}(undef, elems),
        Vector{Float32}(undef, elems),
        Ref(true),
    )
end

"""
    load_k_block!(buf, K_cache, block_id, layer, head_dim, block_size, num_kv_heads)

Flatten a K block from the 5D cache into a contiguous buffer for SIMD access.
"""
function load_k_block!(
    buf::Vector{Float32},
    K_cache::Array{Float32, 5},
    block_id::Int32,
    layer::Int,
    head_dim::Int,
    block_size::Int,
    num_kv_heads::Int,
)
    idx = 0
    for h in 1:num_kv_heads, t in 1:block_size, d in 1:head_dim
        idx += 1
        @inbounds buf[idx] = K_cache[d, t, h, block_id, layer]
    end
    return nothing
end

"""
    load_v_block!(buf, V_cache, block_id, layer, head_dim, block_size, num_kv_heads)

Flatten a V block from the 5D cache into a contiguous buffer for SIMD access.
"""
function load_v_block!(
    buf::Vector{Float32},
    V_cache::Array{Float32, 5},
    block_id::Int32,
    layer::Int,
    head_dim::Int,
    block_size::Int,
    num_kv_heads::Int,
)
    idx = 0
    for h in 1:num_kv_heads, t in 1:block_size, d in 1:head_dim
        idx += 1
        @inbounds buf[idx] = V_cache[d, t, h, block_id, layer]
    end
    return nothing
end

"""
    get_k_view(buf, kv_head, block_size, head_dim) -> AbstractArray

Return a view into a double-buffer K block for a specific KV head.
Layout in buf: [head_dim × block_size × num_kv_heads], head-major.
"""
function get_k_view(buf::Vector{Float32}, kv_head::Int, block_size::Int, head_dim::Int)
    offset = (kv_head - 1) * head_dim * block_size
    sub = @view buf[offset+1:offset+head_dim*block_size]
    return reshape(sub, (head_dim, block_size))
end

"""
    get_v_view(buf, kv_head, block_size, head_dim) -> AbstractArray

Return a view into a double-buffer V block for a specific KV head.
"""
function get_v_view(buf::Vector{Float32}, kv_head::Int, block_size::Int, head_dim::Int)
    offset = (kv_head - 1) * head_dim * block_size
    sub = @view buf[offset+1:offset+head_dim*block_size]
    return reshape(sub, (head_dim, block_size))
end
