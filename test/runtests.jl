# Correctness tests for JuliaPagedAttn
# Compares paged attention output against a reference (non-paged) implementation.
using Test
using Random

# Load the module
push!(LOAD_PATH, joinpath(@__DIR__, "..", "src"))
using JuliaPagedAttn

Random.seed!(42)

"""
    reference_attention(Q, K_full, V_full, scale)

Standard (non-paged) attention for correctness comparison.
  Q:       [head_dim, num_heads, num_seqs]
  K_full:  [head_dim, num_kv_heads, seq_len]
  V_full:  [head_dim, num_kv_heads, seq_len]
  Returns: [head_dim, num_heads, num_seqs]
"""
function reference_attention(
    Q::Matrix{Float32},
    K_full::Array{Float32, 3},
    V_full::Array{Float32, 3},
    scale::Float32,
)
    head_dim = size(Q, 1) ÷ 1  # Q is [head_dim * num_heads, num_seqs]
    # We'll flatten heads into the first dimension
    head_dim_size = size(K_full, 1)
    num_kv_heads = size(K_full, 2)
    seq_len = size(K_full, 3)
    num_seqs = size(Q, 2)
    num_heads = size(Q, 1) ÷ head_dim_size
    heads_per_kv = num_heads ÷ num_kv_heads

    O = zeros(Float32, head_dim_size * num_heads, num_seqs)

    for s in 1:num_seqs
        for h in 1:num_heads
            kv_h = (h - 1) ÷ heads_per_kv + 1
            q_start = (h - 1) * head_dim_size + 1
            q_end = h * head_dim_size
            q_h = @view Q[q_start:q_end, s]

            # Compute scores: [seq_len]
            scores = zeros(Float32, seq_len)
            for t in 1:seq_len
                for d in 1:head_dim_size
                    scores[t] += q_h[d] * K_full[d, kv_h, t]
                end
                scores[t] *= scale
            end

            # Softmax
            m = maximum(scores)
            exp_scores = exp.(scores .- m)
            denom = sum(exp_scores) + 1.0f-30
            weights = exp_scores ./ denom

            # Weighted sum of values
            o_h = @view O[q_start:q_end, s]
            for t in 1:seq_len
                for d in 1:head_dim_size
                    o_h[d] += weights[t] * V_full[d, kv_h, t]
                end
            end
        end
    end
    return O
end

"""
    populate_cache_from_flat!(K_cache, V_cache, K_flat, V_flat, block_table, seq_idx, seq_len, layer, block_size)

Copy flat K/V data into the paged cache for a single sequence.
  K_flat/V_flat: [head_dim, num_kv_heads, seq_len]
"""
function populate_cache_from_flat!(
    K_cache::Array{Float32, 5},
    V_cache::Array{Float32, 5},
    K_flat::Array{Float32, 3},
    V_flat::Array{Float32, 3},
    block_table::Matrix{Int32},
    seq_idx::Int,
    seq_len::Int,
    layer::Int,
    block_size::Int,
)
    head_dim = size(K_flat, 1)
    num_kv_heads = size(K_flat, 2)

    for pos in 1:seq_len
        block_idx = (pos - 1) ÷ block_size + 1
        offset = (pos - 1) % block_size + 1
        phys = block_table[block_idx, seq_idx]

        for d in 1:head_dim, h in 1:num_kv_heads
            K_cache[d, offset, h, phys, layer] = K_flat[d, h, pos]
            V_cache[d, offset, h, phys, layer] = V_flat[d, h, pos]
        end
    end
    return nothing
end

# ============================================================
# Test configuration
# ============================================================
const HEAD_DIM = 64
const NUM_HEADS = 8
const NUM_KV_HEADS = 2
const BLOCK_SIZE = 16
const NUM_LAYERS = 1
const NUM_BLOCKS = 50
const MAX_SEQ_LEN = 256
const MAX_SEQS = 8

@testset "JuliaPagedAttn Correctness" begin

    @testset "1. Single sequence, single block" begin
        engine = PagedEngine(HEAD_DIM, NUM_HEADS, NUM_KV_HEADS, MAX_SEQ_LEN, NUM_LAYERS, BLOCK_SIZE, NUM_BLOCKS, MAX_SEQS)
        ctx_len = 12  # fits in one block

        # Allocate blocks
        blocks = allocate_seq_blocks!(engine, 1, ctx_len)

        # Random K/V data
        K_flat = randn(Float32, HEAD_DIM, NUM_KV_HEADS, ctx_len)
        V_flat = randn(Float32, HEAD_DIM, NUM_KV_HEADS, ctx_len)

        populate_cache_from_flat!(engine.K_cache, engine.V_cache, K_flat, V_flat, engine.block_table, 1, ctx_len, 1, BLOCK_SIZE)

        # Random query
        Q = randn(Float32, HEAD_DIM * NUM_HEADS, 1)
        O = zeros(Float32, HEAD_DIM * NUM_HEADS, 1)
        scale = Float32(1.0 / sqrt(Float64(HEAD_DIM)))

        paged_attention_cpu!(O, Q, engine.K_cache, engine.V_cache, engine.block_table, engine.context_lengths, 1, scale)

        O_ref = reference_attention(Q, K_flat, V_flat, scale)

        @test isapprox(O, O_ref, atol=1e-4)
    end

    @testset "2. Single sequence, multiple blocks" begin
        engine = PagedEngine(HEAD_DIM, NUM_HEADS, NUM_KV_HEADS, MAX_SEQ_LEN, NUM_LAYERS, BLOCK_SIZE, NUM_BLOCKS, MAX_SEQS)
        ctx_len = 40  # spans 3 blocks (16+16+8)

        allocate_seq_blocks!(engine, 1, ctx_len)

        K_flat = randn(Float32, HEAD_DIM, NUM_KV_HEADS, ctx_len)
        V_flat = randn(Float32, HEAD_DIM, NUM_KV_HEADS, ctx_len)
        populate_cache_from_flat!(engine.K_cache, engine.V_cache, K_flat, V_flat, engine.block_table, 1, ctx_len, 1, BLOCK_SIZE)

        Q = randn(Float32, HEAD_DIM * NUM_HEADS, 1)
        O = zeros(Float32, HEAD_DIM * NUM_HEADS, 1)
        scale = Float32(1.0 / sqrt(Float64(HEAD_DIM)))

        paged_attention_cpu!(O, Q, engine.K_cache, engine.V_cache, engine.block_table, engine.context_lengths, 1, scale)
        O_ref = reference_attention(Q, K_flat, V_flat, scale)

        @test isapprox(O, O_ref, atol=1e-4)
    end

    @testset "3. Multiple sequences, different lengths" begin
        engine = PagedEngine(HEAD_DIM, NUM_HEADS, NUM_KV_HEADS, MAX_SEQ_LEN, NUM_LAYERS, BLOCK_SIZE, NUM_BLOCKS, MAX_SEQS)
        seq_lens = [12, 36, 64, 20]
        num_seqs = length(seq_lens)

        for (i, sl) in enumerate(seq_lens)
            allocate_seq_blocks!(engine, i, sl)
            K_flat = randn(Float32, HEAD_DIM, NUM_KV_HEADS, sl)
            V_flat = randn(Float32, HEAD_DIM, NUM_KV_HEADS, sl)
            populate_cache_from_flat!(engine.K_cache, engine.V_cache, K_flat, V_flat, engine.block_table, i, sl, 1, BLOCK_SIZE)
        end

        Q = randn(Float32, HEAD_DIM * NUM_HEADS, num_seqs)
        O = zeros(Float32, HEAD_DIM * NUM_HEADS, num_seqs)
        scale = Float32(1.0 / sqrt(Float64(HEAD_DIM)))

        paged_attention_cpu!(O, Q, engine.K_cache, engine.V_cache, engine.block_table, engine.context_lengths, 1, scale)

        # Compare each sequence independently
        for (i, sl) in enumerate(seq_lens)
            K_flat = zeros(Float32, HEAD_DIM, NUM_KV_HEADS, sl)
            V_flat = zeros(Float32, HEAD_DIM, NUM_KV_HEADS, sl)
            for pos in 1:sl
                bi = (pos - 1) ÷ BLOCK_SIZE + 1
                off = (pos - 1) % BLOCK_SIZE + 1
                phys = engine.block_table[bi, i]
                K_flat[:, :, pos] .= @view engine.K_cache[:, off, :, phys, 1]
                V_flat[:, :, pos] .= @view engine.V_cache[:, off, :, phys, 1]
            end
            O_ref = reference_attention(copy(@view(Q[:, i:i])), K_flat, V_flat, scale)
            @test isapprox(@view(O[:, i:i]), O_ref, atol=1e-4)
        end
    end

    @testset "4. GQA: num_kv_heads < num_heads" begin
        @test NUM_HEADS > NUM_KV_HEADS  # sanity check
        @test NUM_HEADS % NUM_KV_HEADS == 0
    end

    @testset "5. Last block partial (context_len not divisible by block_size)" begin
        engine = PagedEngine(HEAD_DIM, NUM_HEADS, NUM_KV_HEADS, MAX_SEQ_LEN, NUM_LAYERS, BLOCK_SIZE, NUM_BLOCKS, MAX_SEQS)
        ctx_len = 25  # 16 + 9, second block is partial

        allocate_seq_blocks!(engine, 1, ctx_len)
        K_flat = randn(Float32, HEAD_DIM, NUM_KV_HEADS, ctx_len)
        V_flat = randn(Float32, HEAD_DIM, NUM_KV_HEADS, ctx_len)
        populate_cache_from_flat!(engine.K_cache, engine.V_cache, K_flat, V_flat, engine.block_table, 1, ctx_len, 1, BLOCK_SIZE)

        Q = randn(Float32, HEAD_DIM * NUM_HEADS, 1)
        O = zeros(Float32, HEAD_DIM * NUM_HEADS, 1)
        scale = Float32(1.0 / sqrt(Float64(HEAD_DIM)))

        paged_attention_cpu!(O, Q, engine.K_cache, engine.V_cache, engine.block_table, engine.context_lengths, 1, scale)
        O_ref = reference_attention(Q, K_flat, V_flat, scale)

        @test isapprox(O, O_ref, atol=1e-4)
    end

    @testset "6. CoW fork: shared prefix, separate outputs" begin
        engine = PagedEngine(HEAD_DIM, NUM_HEADS, NUM_KV_HEADS, MAX_SEQ_LEN, NUM_LAYERS, BLOCK_SIZE, NUM_BLOCKS, MAX_SEQS)

        # Seq 1: 32 tokens
        allocate_seq_blocks!(engine, 1, 32)
        K1 = randn(Float32, HEAD_DIM, NUM_KV_HEADS, 32)
        V1 = randn(Float32, HEAD_DIM, NUM_KV_HEADS, 32)
        populate_cache_from_flat!(engine.K_cache, engine.V_cache, K1, V1, engine.block_table, 1, 32, 1, BLOCK_SIZE)

        # Seq 2: shares seq 1's blocks via CoW
        mgr = engine.block_manager
        num_blocks_needed = cld(32, BLOCK_SIZE)
        new_blocks = Vector{Int32}(undef, num_blocks_needed)
        for b in 1:num_blocks_needed
            old_block = engine.block_table[b, 1]
            new_block = cow_fork!(mgr, old_block)
            if new_block != old_block
                copy_block_data!(engine.K_cache, engine.V_cache, old_block, new_block, 1, HEAD_DIM, BLOCK_SIZE, NUM_KV_HEADS)
            end
            engine.block_table[b, 2] = new_block
            new_blocks[b] = new_block
        end
        engine.context_lengths[2] = 32

        # Both should produce the same output for the same query
        q_single = randn(Float32, HEAD_DIM * NUM_HEADS, 1)
        Q = hcat(q_single, q_single)
        O = zeros(Float32, HEAD_DIM * NUM_HEADS, 2)
        scale = Float32(1.0 / sqrt(Float64(HEAD_DIM)))

        paged_attention_cpu!(O, Q, engine.K_cache, engine.V_cache, engine.block_table, engine.context_lengths, 1, scale)

        @test isapprox(@view(O[:, 1]), @view(O[:, 2]), atol=1e-5)
    end

    @testset "7. Context length = 1 (decode step)" begin
        engine = PagedEngine(HEAD_DIM, NUM_HEADS, NUM_KV_HEADS, MAX_SEQ_LEN, NUM_LAYERS, BLOCK_SIZE, NUM_BLOCKS, MAX_SEQS)
        ctx_len = 1

        allocate_seq_blocks!(engine, 1, ctx_len)
        K_flat = randn(Float32, HEAD_DIM, NUM_KV_HEADS, 1)
        V_flat = randn(Float32, HEAD_DIM, NUM_KV_HEADS, 1)
        populate_cache_from_flat!(engine.K_cache, engine.V_cache, K_flat, V_flat, engine.block_table, 1, ctx_len, 1, BLOCK_SIZE)

        Q = randn(Float32, HEAD_DIM * NUM_HEADS, 1)
        O = zeros(Float32, HEAD_DIM * NUM_HEADS, 1)
        scale = Float32(1.0 / sqrt(Float64(HEAD_DIM)))

        paged_attention_cpu!(O, Q, engine.K_cache, engine.V_cache, engine.block_table, engine.context_lengths, 1, scale)
        O_ref = reference_attention(Q, K_flat, V_flat, scale)

        @test isapprox(O, O_ref, atol=1e-4)
    end

    @testset "8. Block manager: alloc/free/cow" begin
        mgr = UnifiedCacheManager(16, 10)

        blocks_a = allocate_blocks!(mgr, 3)
        @test length(blocks_a) == 3
        @test free_block_count(mgr) == 7

        blocks_b = allocate_blocks!(mgr, 2)
        @test length(blocks_b) == 2
        @test free_block_count(mgr) == 5

        # CoW: refcount=1, no copy needed
        result = cow_fork!(mgr, blocks_a[1])
        @test result == blocks_a[1]

        # Increment refcount
        lock(mgr.lock) do
            mgr.ref_counts[blocks_a[1]] += 1
        end
        cow_block = cow_fork!(mgr, blocks_a[1])
        @test cow_block != blocks_a[1]
        @test free_block_count(mgr) == 4

        free_blocks!(mgr, blocks_a)
        free_blocks!(mgr, blocks_b)
        free_blocks!(mgr, Int32[cow_block])
        @test free_block_count(mgr) == 10
    end

    @testset "9. Kernel configs: naive vs turbo vs prefetch" begin
        engine = PagedEngine(HEAD_DIM, NUM_HEADS, NUM_KV_HEADS, MAX_SEQ_LEN, NUM_LAYERS, BLOCK_SIZE, NUM_BLOCKS, MAX_SEQS)
        ctx_len = 48

        allocate_seq_blocks!(engine, 1, ctx_len)
        K_flat = randn(Float32, HEAD_DIM, NUM_KV_HEADS, ctx_len)
        V_flat = randn(Float32, HEAD_DIM, NUM_KV_HEADS, ctx_len)
        populate_cache_from_flat!(engine.K_cache, engine.V_cache, K_flat, V_flat, engine.block_table, 1, ctx_len, 1, BLOCK_SIZE)

        Q = randn(Float32, HEAD_DIM * NUM_HEADS, 1)
        scale = Float32(1.0 / sqrt(Float64(HEAD_DIM)))
        O_ref = reference_attention(Q, K_flat, V_flat, scale)

        for (name, cfg) in [("naive", NAIVE_CONFIG), ("default", DEFAULT_CONFIG), ("aggressive", AGGRESSIVE_CONFIG)]
            O_test = zeros(Float32, HEAD_DIM * NUM_HEADS, 1)
            paged_attention_cpu!(O_test, Q, engine.K_cache, engine.V_cache, engine.block_table, engine.context_lengths, 1, scale; config=cfg)
            @test isapprox(O_test, O_ref, atol=1e-3)
        end
    end
end

println("\nAll tests passed!")
