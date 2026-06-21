# Benchmarking suite for JuliaPagedAttn
# Compares paged attention with different kernel configs against standard attention.
# Sweeps over context lengths, batch sizes, and head dimensions.
# Usage: julia --project=. bench/benchmark.jl
using Random
using Printf

using JuliaPagedAttn

Random.seed!(42)

# ============================================================
# Reference attention (same as in tests)
# ============================================================
function reference_attention(
    Q::Matrix{Float32},
    K_full::Array{Float32, 3},
    V_full::Array{Float32, 3},
    scale::Float32,
)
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

            scores = zeros(Float32, seq_len)
            for t in 1:seq_len
                for d in 1:head_dim_size
                    scores[t] += q_h[d] * K_full[d, kv_h, t]
                end
                scores[t] *= scale
            end

            m = maximum(scores)
            exp_scores = exp.(scores .- m)
            denom = sum(exp_scores) + 1.0f-30
            weights = exp_scores ./ denom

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

function populate_cache_from_flat!(K_cache, V_cache, K_flat, V_flat, block_table, seq_idx, seq_len, layer, block_size)
    head_dim = size(K_flat, 1)
    num_kv_heads = size(K_flat, 2)
    for pos in 1:seq_len
        bi = (pos - 1) ÷ block_size + 1
        off = (pos - 1) % block_size + 1
        phys = block_table[bi, seq_idx]
        for d in 1:head_dim, h in 1:num_kv_heads
            K_cache[d, off, h, phys, layer] = K_flat[d, h, pos]
            V_cache[d, off, h, phys, layer] = V_flat[d, h, pos]
        end
    end
end

# ============================================================
# Benchmark runner
# ============================================================
function run_benchmark()
    println("=" ^ 72)
    println("  JuliaPagedAttn Benchmark Suite")
    println("=" ^ 72)
    println()

    configs = [
        ("naive      ", NAIVE_CONFIG),
        ("default    ", DEFAULT_CONFIG),
        ("aggressive ", AGGRESSIVE_CONFIG),
    ]

    # Sweep 1: Context length (single sequence)
    println("--- Sweep 1: Context Length (1 seq, head_dim=64, 8 heads, 2 KV heads) ---")
    println(@sprintf("%-12s  %-14s  %-14s  %-14s  %-14s", "CtxLen", "Ref (ms)", "Naive (ms)", "Default (ms)", "Aggressive (ms)"))
    println("-" ^ 72)

    for ctx_len in [128, 256, 512, 1024, 2048]
        head_dim, num_heads, num_kv_heads, block_size = 64, 8, 2, 16
        num_blocks = cld(ctx_len, block_size) + 10

        engine = PagedEngine(head_dim, num_heads, num_kv_heads, ctx_len, 1, block_size, num_blocks, 4)
        allocate_seq_blocks!(engine, 1, ctx_len)

        K_flat = randn(Float32, head_dim, num_kv_heads, ctx_len)
        V_flat = randn(Float32, head_dim, num_kv_heads, ctx_len)
        populate_cache_from_flat!(engine.K_cache, engine.V_cache, K_flat, V_flat, engine.block_table, 1, ctx_len, 1, block_size)

        Q = randn(Float32, head_dim * num_heads, 1)
        O = zeros(Float32, head_dim * num_heads, 1)
        scale = Float32(1.0 / sqrt(Float64(head_dim)))

        # Reference (warmup + measure)
        for _ in 1:3 reference_attention(Q, K_flat, V_flat, scale) end
        t_ref = @elapsed for _ in 1:10 reference_attention(Q, K_flat, V_flat, scale) end
        t_ref = t_ref / 10 * 1000

        # Paged configs
        times = Float64[]
        for (name, cfg) in configs
            fill!(O, 0.0f0)
            for _ in 1:3 paged_attention_cpu!(O, Q, engine.K_cache, engine.V_cache, engine.block_table, engine.context_lengths, 1, scale; config=cfg) end
            t = @elapsed for _ in 1:10 paged_attention_cpu!(O, Q, engine.K_cache, engine.V_cache, engine.block_table, engine.context_lengths, 1, scale; config=cfg) end
            push!(times, t / 10 * 1000)
        end

        println(@sprintf("%-12d  %-14.3f  %-14.3f  %-14.3f  %-14.3f", ctx_len, t_ref, times[1], times[2], times[3]))
    end

    # Sweep 2: Batch size
    println()
    println("--- Sweep 2: Batch Size (ctx_len=512, head_dim=64, 8 heads, 2 KV heads) ---")
    println(@sprintf("%-12s  %-14s  %-14s  %-14s  %-14s", "BatchSize", "Ref (ms)", "Naive (ms)", "Default (ms)", "Aggressive (ms)"))
    println("-" ^ 72)

    ctx_len = 512
    for batch_size in [1, 2, 4, 8]
        head_dim, num_heads, num_kv_heads, block_size = 64, 8, 2, 16
        blocks_per_seq = cld(ctx_len, block_size)
        num_blocks = blocks_per_seq * batch_size + 16
        max_seqs = batch_size + 2

        engine = PagedEngine(head_dim, num_heads, num_kv_heads, ctx_len, 1, block_size, num_blocks, max_seqs)

        for i in 1:batch_size
            allocate_seq_blocks!(engine, i, ctx_len)
            K_flat = randn(Float32, head_dim, num_kv_heads, ctx_len)
            V_flat = randn(Float32, head_dim, num_kv_heads, ctx_len)
            populate_cache_from_flat!(engine.K_cache, engine.V_cache, K_flat, V_flat, engine.block_table, i, ctx_len, 1, block_size)
        end

        Q = randn(Float32, head_dim * num_heads, batch_size)
        O = zeros(Float32, head_dim * num_heads, batch_size)
        scale = Float32(1.0 / sqrt(Float64(head_dim)))

        # Reference: process each seq independently
        for _ in 1:3
            for i in 1:batch_size
                K_f = randn(Float32, head_dim, num_kv_heads, ctx_len)
                V_f = randn(Float32, head_dim, num_kv_heads, ctx_len)
                reference_attention(copy(@view(Q[:, i:i])), K_f, V_f, scale)
            end
        end
        t_ref = @elapsed for _ in 1:10
            for i in 1:batch_size
                K_f = randn(Float32, head_dim, num_kv_heads, ctx_len)
                V_f = randn(Float32, head_dim, num_kv_heads, ctx_len)
                reference_attention(copy(@view(Q[:, i:i])), K_f, V_f, scale)
            end
        end
        t_ref = t_ref / 10 * 1000

        # Paged configs
        times = Float64[]
        for (name, cfg) in configs
            fill!(O, 0.0f0)
            for _ in 1:3 paged_attention_cpu!(O, Q, engine.K_cache, engine.V_cache, engine.block_table, engine.context_lengths, 1, scale; config=cfg) end
            t = @elapsed for _ in 1:10 paged_attention_cpu!(O, Q, engine.K_cache, engine.V_cache, engine.block_table, engine.context_lengths, 1, scale; config=cfg) end
            push!(times, t / 10 * 1000)
        end

        println(@sprintf("%-12d  %-14.3f  %-14.3f  %-14.3f  %-14.3f", batch_size, t_ref, times[1], times[2], times[3]))
    end

    println()
    println("=" ^ 72)
    println("  Benchmark complete.")
    println("=" ^ 72)
end

run_benchmark()
