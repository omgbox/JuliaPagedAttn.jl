"""
Continuous batching scheduler for JuliaPagedAttn.

Manages dynamic request inflow/outflow, prefix CoW sharing,
and coordinates the attention kernel with the block manager.
"""

"""
    RequestStatus

State machine for request lifecycle.
"""
@enum RequestStatus WAITING RUNNING DONE

"""
    SequenceState

Tracks the state of a single sequence in the scheduler.
"""
mutable struct SequenceState
    request_id::Int
    seq_slot::Int                  # index in the engine's block_table (1-based)
    context_length::Int32
    max_context_len::Int32
    status::RequestStatus
    allocated_blocks::Vector{Int32}
end

"""
    RequestScheduler

Continuous batching scheduler that manages request inflow/outflow.
"""
mutable struct RequestScheduler
    engine::PagedEngine
    sequences::Dict{Int, SequenceState}
    waiting_queue::Vector{Int}
    next_request_id::Base.RefValue{Int}
    batch_size::Int
    max_sequences::Int
    output_cache::Matrix{Float32}    # [head_dim * num_heads, max_sequences]
    query_cache::Matrix{Float32}     # [head_dim * num_heads, max_sequences]
end

function RequestScheduler(
    engine::PagedEngine;
    batch_size::Int = 16,
)
    hd = Int(engine.head_dim)
    nh = Int(engine.num_heads)
    ms = Int(engine.max_seq_len)

    RequestScheduler(
        engine,
        Dict{Int, SequenceState}(),
        Int[],
        Ref(0),
        batch_size,
        Int(size(engine.block_table, 2)),
        zeros(Float32, hd * nh, size(engine.block_table, 2)),
        zeros(Float32, hd * nh, size(engine.block_table, 2)),
    )
end

"""
    submit_request!(sched, prompt_len) -> request_id

Submit a new request with the given prompt length.
Allocates blocks and places the request in the waiting queue.
"""
function submit_request!(sched::RequestScheduler, prompt_len::Int)::Int
    sched.next_request_id[] += 1
    req_id = sched.next_request_id[]

    # Find a free slot
    slot = _find_free_slot(sched)
    if slot === nothing
        error("No free sequence slots available. Max = $(sched.max_sequences)")
    end

    # Allocate blocks for the prompt
    block_size = Int(sched.engine.block_manager.block_size)
    blocks_needed = cld(prompt_len, block_size)
    allocated = allocate_blocks!(sched.engine.block_manager, blocks_needed)

    # Fill block table
    for b in 1:blocks_needed
        sched.engine.block_table[b, slot] = allocated[b]
    end
    sched.engine.context_lengths[slot] = Int32(prompt_len)

    seq_state = SequenceState(
        req_id,
        slot,
        Int32(prompt_len),
        Int32(sched.engine.max_seq_len),
        WAITING,
        allocated,
    )

    sched.sequences[req_id] = seq_state
    push!(sched.waiting_queue, req_id)

    return req_id
end

"""
    schedule_batch!(sched) -> Vector{Int}

Move up to `batch_size` sequences from waiting to running.
Returns the list of request IDs that were scheduled.
"""
function schedule_batch!(sched::RequestScheduler)::Vector{Int}
    scheduled = Int[]
    while length(scheduled) < sched.batch_size && !isempty(sched.waiting_queue)
        req_id = popfirst!(sched.waiting_queue)
        seq = sched.sequences[req_id]
        seq.status = RUNNING
        push!(scheduled, req_id)
    end
    return scheduled
end

"""
    step!(sched, token_generator)

Run one decode step for all running sequences.
`token_generator` is a function: (Q_matrix, seq_slot) -> new_token_embedding
"""
function step!(sched::RequestScheduler, token_generator)
    running_ids = filter(id -> sched.sequences[id].status == RUNNING, collect(keys(sched.sequences)))
    if isempty(running_ids)
        return Int[]
    end

    batch_slots = Int[ sched.sequences[id].seq_slot for id in running_ids ]
    batch_size = length(batch_slots)

    # Build batched Q matrix (in production, this comes from the transformer)
    Q = @view sched.query_cache[:, 1:batch_size]

    # Build batched block table view
    max_blocks = size(sched.engine.block_table, 1)
    bt_batch = zeros(Int32, max_blocks, batch_size)
    ctx_lengths = zeros(Int32, batch_size)

    for (i, slot) in enumerate(batch_slots)
        bt_batch[:, i] .= @view sched.engine.block_table[:, slot]
        ctx_lengths[i] = sched.engine.context_lengths[slot]
    end

    O = @view sched.output_cache[:, 1:batch_size]

    # Run attention for each layer
    for layer in 1:Int(sched.engine.num_layers)
        fill!(O, 0.0f0)
        paged_attention_cpu!(
            O, Q,
            sched.engine.K_cache, sched.engine.V_cache,
            bt_batch, ctx_lengths,
            layer, sched.engine.scale;
            config = DEFAULT_CONFIG,
        )
    end

    # Generate new tokens (caller's function processes the output)
    finished = Int[]
    for (i, id) in enumerate(running_ids)
        seq = sched.sequences[id]
        seq.context_length += 1

        if seq.context_length >= seq.max_context_len
            seq.status = DONE
            push!(finished, id)
        end
    end

    return finished
end

"""
    finish_request!(sched, request_id)

Free all blocks for a completed request and remove it from the scheduler.
"""
function finish_request!(sched::RequestScheduler, request_id::Int)
    seq = sched.sequences[request_id]
    if seq.status == RUNNING
        # Remove from waiting if still there
        filter!(id -> id != request_id, sched.waiting_queue)
    end

    # Free blocks
    free_seq_blocks!(sched.engine, seq.seq_slot)
    delete!(sched.sequences, request_id)
    return nothing
end

"""
    cow_share_prefix!(sched, src_id, dst_id)

Fork the block table from src to dst using Copy-on-Write.
Both sequences share the same physical blocks until one writes.
"""
function cow_share_prefix!(sched::RequestScheduler, src_id::Int, dst_id::Int)
    src = sched.sequences[src_id]
    dst = sched.sequences[dst_id]

    block_size = Int(sched.engine.block_manager.block_size)
    num_blocks = cld(Int(src.context_length), block_size)

    new_blocks = Vector{Int32}(undef, num_blocks)
    for b in 1:num_blocks
        src_block = sched.engine.block_table[b, src.seq_slot]
        new_block = cow_fork!(sched.engine.block_manager, src_block)

        if new_block != src_block
            # CoW triggered: copy the data
            for layer in 1:Int(sched.engine.num_layers)
                copy_block_data!(
                    sched.engine.K_cache, sched.engine.V_cache,
                    src_block, new_block, layer,
                    Int(sched.engine.head_dim),
                    block_size,
                    Int(sched.engine.num_kv_heads),
                )
            end
        end

        sched.engine.block_table[b, dst.seq_slot] = new_block
        new_blocks[b] = new_block
    end

    dst.allocated_blocks = new_blocks
    dst.context_length = src.context_length
    return nothing
end

"""
    _find_free_slot(sched) -> Union{Int, Nothing}

Find an unused slot in the engine's block table.
"""
function _find_free_slot(sched::RequestScheduler)::Union{Int, Nothing}
    used_slots = Set{Int}()
    for (_, seq) in sched.sequences
        push!(used_slots, seq.seq_slot)
    end

    for slot in 1:sched.max_sequences
        if !(slot in used_slots)
            return slot
        end
    end
    return nothing
end

"""
    active_request_count(sched) -> Int

Return the number of active (waiting + running) requests.
"""
function active_request_count(sched::RequestScheduler)::Int
    return length(sched.sequences)
end

"""
    waiting_count(sched) -> Int

Return the number of requests in the waiting queue.
"""
function waiting_count(sched::RequestScheduler)::Int
    return length(sched.waiting_queue)
end
