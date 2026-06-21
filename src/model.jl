"""
Minimal GPT-2 style transformer that uses the PagedAttention engine for KV cache management.

Demonstrates end-to-end integration: token embedding -> paged attention -> LM head -> text generation.
"""

"""
    LayerNorm

Simple layer normalization (no learned parameters for the minimal demo).
"""
struct LayerNorm
    weight::Matrix{Float32}
    bias::Matrix{Float32}
    eps::Float32
end

function LayerNorm(dim::Int; eps::Float32=1.0f-5)
    LayerNorm(ones(Float32, dim, 1), zeros(Float32, dim, 1), eps)
end

function (ln::LayerNorm)(x::Matrix{Float32})
    dim, seq_len = size(x)
    mu = zeros(Float32, 1, seq_len)
    v = zeros(Float32, 1, seq_len)
    for s in 1:seq_len
        s_val = 0.0f0
        @turbo for d in 1:dim
            s_val += x[d, s]
        end
        mu[1, s] = s_val / dim
    end
    for s in 1:seq_len
        s_val = 0.0f0
        @turbo for d in 1:dim
            s_val += (x[d, s] - mu[1, s])^2
        end
        v[1, s] = s_val / dim
    end
    x_norm = (x .- mu) ./ sqrt.(v .+ ln.eps)
    return x_norm .* ln.weight .+ ln.bias
end

"""
    Linear

Dense projection layer.
"""
struct Linear
    weight::Matrix{Float32}
    bias::Vector{Float32}
end

function Linear(in_dim::Int, out_dim::Int)
    scale = Float32(sqrt(2.0 / (in_dim + out_dim)))
    Linear(randn(Float32, out_dim, in_dim) .* scale, zeros(Float32, out_dim))
end

function (l::Linear)(x::Matrix{Float32})
    return l.weight * x .+ l.bias
end

"""
    PagedMultiHeadAttention

Multi-head attention using the paged KV cache engine.
"""
struct PagedMultiHeadAttention
    q_proj::Linear
    k_proj::Linear
    v_proj::Linear
    o_proj::Linear
    num_heads::Int
    num_kv_heads::Int
    head_dim::Int
    scale::Float32
end

function PagedMultiHeadAttention(embed_dim::Int, num_heads::Int, num_kv_heads::Int)
    @assert num_heads % num_kv_heads == 0
    head_dim = embed_dim ÷ num_heads
    scale = Float32(1.0 / sqrt(Float64(head_dim)))

    PagedMultiHeadAttention(
        Linear(embed_dim, num_heads * head_dim),
        Linear(embed_dim, num_kv_heads * head_dim),
        Linear(embed_dim, num_kv_heads * head_dim),
        Linear(num_heads * head_dim, embed_dim),
        num_heads,
        num_kv_heads,
        head_dim,
        scale,
    )
end

"""
    PagedTransformerBlock

Single transformer block: Attention + FFN with residual connections.
"""
struct PagedTransformerBlock
    ln1::LayerNorm
    attn::PagedMultiHeadAttention
    ln2::LayerNorm
    ffn_up::Linear
    ffn_down::Linear
end

function PagedTransformerBlock(embed_dim::Int, num_heads::Int, num_kv_heads::Int; ffn_dim::Int=4*embed_dim)
    PagedTransformerBlock(
        LayerNorm(embed_dim),
        PagedMultiHeadAttention(embed_dim, num_heads, num_kv_heads),
        LayerNorm(embed_dim),
        Linear(embed_dim, ffn_dim),
        Linear(ffn_dim, embed_dim),
    )
end

"""
    gelu(x)

GELU activation function.
"""
@inline function gelu(x::Float32)::Float32
    return 0.5f0 * x * (1.0f0 + tanh(Float32(sqrt(2.0 / π)) * (x + 0.044715f0 * x^3)))
end

"""
    PagedGPT2

Minimal GPT-2 style model using paged attention for KV cache management.

Architecture:
  Token Embedding -> [N x TransformerBlock] -> LayerNorm -> LM Head -> Logits

Each TransformerBlock uses the paged engine for attention, enabling:
  - Efficient KV cache with block allocation
  - Copy-on-Write for shared prefixes
  - Software prefetch for cache-friendly access
"""
struct PagedGPT2
    vocab_size::Int
    embed_dim::Int
    max_seq_len::Int
    num_layers::Int
    num_heads::Int
    num_kv_heads::Int
    head_dim::Int
    token_embed::Matrix{Float32}
    pos_embed::Matrix{Float32}
    blocks::Vector{PagedTransformerBlock}
    ln_final::LayerNorm
    lm_head::Linear
end

function PagedGPT2(
    vocab_size::Int;
    embed_dim::Int=128,
    num_heads::Int=8,
    num_kv_heads::Int=2,
    max_seq_len::Int=1024,
    num_layers::Int=4,
)
    head_dim = embed_dim ÷ num_heads
    @assert embed_dim % num_heads == 0
    @assert head_dim * num_heads == embed_dim

    scale = Float32(sqrt(2.0 / (vocab_size + embed_dim)))
    token_embed = randn(Float32, vocab_size, embed_dim) .* scale
    pos_embed = randn(Float32, max_seq_len, embed_dim) .* Float32(0.02)

    blocks = [PagedTransformerBlock(embed_dim, num_heads, num_kv_heads) for _ in 1:num_layers]

    PagedGPT2(
        vocab_size,
        embed_dim,
        max_seq_len,
        num_layers,
        num_heads,
        num_kv_heads,
        head_dim,
        token_embed,
        pos_embed,
        blocks,
        LayerNorm(embed_dim),
        Linear(embed_dim, vocab_size),
    )
end

"""
    forward!(model, engine, tokens, layer_idx, start_pos)

Run one transformer layer forward pass, writing K/V to the paged cache.

Arguments:
  model:     PagedGPT2 model
  engine:    PagedEngine for KV cache
  tokens:    [seq_len] token IDs (1-based, for embedding lookup)
  layer_idx: which transformer block to run (1-based)
  start_pos: starting position in the sequence (for position embedding and cache writing)

Returns: hidden states [embed_dim, seq_len]
"""
function forward_layer!(
    model::PagedGPT2,
    engine::PagedEngine,
    hidden::Matrix{Float32},
    seq_idx::Int,
    start_pos::Int,
    layer_idx::Int,
)
    block = model.blocks[layer_idx]

    # Pre-norm + attention
    h_norm = block.ln1(hidden)
    h_attn = _paged_attention_forward!(model, engine, block.attn, h_norm, seq_idx, start_pos, layer_idx)
    hidden = hidden .+ h_attn

    # Pre-norm + FFN
    h_norm = block.ln2(hidden)
    h_ffn = block.ffn_down(gelu.(block.ffn_up(h_norm)))
    hidden = hidden .+ h_ffn

    return hidden
end

"""
    _paged_attention_forward!(model, engine, attn, h_norm, seq_idx, start_pos, layer_idx)

Compute Q/K/V, write K/V to paged cache, run paged attention, project output.
"""
function _paged_attention_forward!(
    model::PagedGPT2,
    engine::PagedEngine,
    attn::PagedMultiHeadAttention,
    h_norm::Matrix{Float32},
    seq_idx::Int,
    start_pos::Int,
    layer_idx::Int,
)
    head_dim = attn.head_dim
    num_heads = attn.num_heads
    num_kv_heads = attn.num_kv_heads
    seq_len = size(h_norm, 2)

    # Compute Q, K, V projections
    Q_all = attn.q_proj(h_norm)  # [num_heads * head_dim, seq_len]
    K_all = attn.k_proj(h_norm)  # [num_kv_heads * head_dim, seq_len]
    V_all = attn.v_proj(h_norm)  # [num_kv_heads * head_dim, seq_len]

    # Write K/V to paged cache
    K_reshaped = zeros(Float32, head_dim, num_kv_heads, seq_len)
    V_reshaped = zeros(Float32, head_dim, num_kv_heads, seq_len)
    for kv_h in 1:num_kv_heads
        offset = (kv_h - 1) * head_dim
        for t in 1:seq_len
            for d in 1:head_dim
                K_reshaped[d, kv_h, t] = K_all[offset + d, t]
                V_reshaped[d, kv_h, t] = V_all[offset + d, t]
            end
        end
    end
    write_kv_cache!(engine, K_reshaped, V_reshaped, seq_idx, start_pos + 1, layer_idx)

    # Batched prefill: treat each position as a separate sequence
    # Position t sees context = start_pos + t
    O = zeros(Float32, head_dim * num_heads, seq_len)

    # Replicate block table row for each position (all share same physical blocks)
    bt_replicated = zeros(Int32, size(engine.block_table, 1), seq_len)
    for t in 1:seq_len
        bt_replicated[:, t] .= @view engine.block_table[:, seq_idx]
    end

    # Context length grows: pos 1 sees start_pos+1, pos 2 sees start_pos+2, etc.
    cl_slice = Int32[start_pos + t for t in 1:seq_len]

    paged_attention_cpu!(
        O, Q_all,
        engine.K_cache, engine.V_cache,
        bt_replicated, cl_slice,
        layer_idx, attn.scale
    )

    return attn.o_proj(O)
end

"""
    generate(model, engine, prompt_tokens; max_new_tokens=50, temperature=1.0, top_k=0)

Autoregressive text generation using the paged engine.

Arguments:
  model:           PagedGPT2 with trained (or random) weights
  engine:          PagedEngine for KV cache
  prompt_tokens:   [prompt_len] token IDs (1-based)
  max_new_tokens:  maximum tokens to generate
  temperature:     sampling temperature (0 = greedy)
  top_k:           top-k sampling (0 = no top-k)

Returns: generated token sequence [prompt_len + new_tokens]
"""
function generate(
    model::PagedGPT2,
    engine::PagedEngine,
    prompt_tokens::Vector{Int};
    max_new_tokens::Int=50,
    temperature::Float32=1.0f0,
    top_k::Int=0,
)
    prompt_len = length(prompt_tokens)
    all_tokens = copy(prompt_tokens)

    # Allocate blocks for the full sequence
    max_len = prompt_len + max_new_tokens
    allocate_seq_blocks!(engine, 1, max_len)

    # === PREFILL: process all prompt tokens ===
    hidden = _embed_tokens(model, prompt_tokens)  # [embed_dim, prompt_len]

    for layer_idx in 1:model.num_layers
        hidden = forward_layer!(model, engine, hidden, 1, 0, layer_idx)
    end

    # Final layer norm
    hidden = model.ln_final(hidden)

    # Get logits for the last position
    logits = model.lm_head(hidden)  # [vocab_size, prompt_len]
    next_logits = logits[:, end]     # [vocab_size]

    # === DECODE: generate tokens one by one ===
    for step in 1:max_new_tokens
        # Sample next token
        next_token = _sample_token(next_logits; temperature=temperature, top_k=top_k)
        push!(all_tokens, next_token)

        # Embed the new token
        q_embed = _embed_single_token(model, next_token)  # [embed_dim, 1]

        # Run through all layers
        hidden = q_embed
        current_pos = prompt_len + step - 1

        for layer_idx in 1:model.num_layers
            block = model.blocks[layer_idx]

            # Attention
            h_norm = block.ln1(hidden)
            h_attn = _decode_attention_step!(model, engine, block.attn, h_norm, 1, current_pos, layer_idx)
            hidden = hidden .+ h_attn

            # FFN
            h_norm = block.ln2(hidden)
            h_ffn = block.ffn_down(gelu.(block.ffn_up(h_norm)))
            hidden = hidden .+ h_ffn
        end

        hidden = model.ln_final(hidden)
        logits = model.lm_head(hidden)
        next_logits = logits[:, 1]
    end

    return all_tokens
end

"""
    _embed_tokens(model, tokens)

Embed a sequence of token IDs.
Returns: [embed_dim, seq_len]
"""
function _embed_tokens(model::PagedGPT2, tokens::Vector{Int}; pos_offset::Int=0)
    seq_len = length(tokens)
    embedded = zeros(Float32, model.embed_dim, seq_len)
    for (i, tok) in enumerate(tokens)
        embedded[:, i] .= model.token_embed[tok, :]
    end
    # Add positional embedding
    for i in 1:seq_len
        p = pos_offset + i
        if p >= 1 && p <= model.max_seq_len
            embedded[:, i] .+= model.pos_embed[p, :]
        end
    end
    return embedded
end

"""
    _embed_single_token(model, token)

Embed a single token ID with position.
Returns: [embed_dim, 1]
"""
function _embed_single_token(model::PagedGPT2, token::Int; pos::Int=0)
    embedded = reshape(model.token_embed[token, :], :, 1)
    if pos > 0 && pos <= model.max_seq_len
        embedded .+= reshape(model.pos_embed[pos, :], :, 1)
    end
    return embedded
end

"""
    _decode_attention_step!(model, engine, attn, h_norm, seq_idx, pos, layer_idx)

Single-step decode attention: compute Q for one token, read K/V from paged cache, run attention.
"""
function _decode_attention_step!(
    model::PagedGPT2,
    engine::PagedEngine,
    attn::PagedMultiHeadAttention,
    h_norm::Matrix{Float32},
    seq_idx::Int,
    pos::Int,
    layer_idx::Int,
)
    head_dim = attn.head_dim
    num_heads = attn.num_heads
    num_kv_heads = attn.num_kv_heads

    # Q, K, V projections
    Q_all = attn.q_proj(h_norm)   # [num_heads * head_dim, 1]
    K_all = attn.k_proj(h_norm)   # [num_kv_heads * head_dim, 1]
    V_all = attn.v_proj(h_norm)   # [num_kv_heads * head_dim, 1]

    # Write new K/V to cache
    K_reshaped = zeros(Float32, head_dim, num_kv_heads, 1)
    V_reshaped = zeros(Float32, head_dim, num_kv_heads, 1)
    for kv_h in 1:num_kv_heads
        offset = (kv_h - 1) * head_dim
        K_reshaped[:, kv_h, 1] .= K_all[offset+1:offset+head_dim]
        V_reshaped[:, kv_h, 1] .= V_all[offset+1:offset+head_dim]
    end
    write_kv_cache!(engine, K_reshaped, V_reshaped, seq_idx, pos + 1, layer_idx)

    # Run paged attention
    ctx_len = pos + 1
    O = zeros(Float32, head_dim * num_heads, 1)

    paged_attention_cpu!(
        O, Q_all,
        engine.K_cache, engine.V_cache,
        engine.block_table, Int32[ctx_len],
        layer_idx, attn.scale
    )

    return attn.o_proj(O)
end

"""
    _sample_token(logits; temperature=1.0, top_k=0, top_p=0.9, repetition_penalty=1.1,
                  recent_tokens=nothing, freq_penalty=0.0, presence_penalty=0.0)

Sample a token from logits with top-k, top-p, and repetition penalty.
"""
function _sample_token(
    logits::Vector{Float32};
    temperature::Float32=1.0f0,
    top_k::Int=0,
    top_p::Float32=0.9f0,
    repetition_penalty::Float32=1.1f0,
    recent_tokens::Union{Nothing,Vector{Int}}=nothing,
    freq_penalty::Float32=0.0f0,
    presence_penalty::Float32=0.0f0,
)
    if temperature == 0.0f0
        return argmax(logits)
    end

    scaled = copy(logits)

    # Apply frequency and presence penalties
    if recent_tokens !== nothing && (freq_penalty > 0.0f0 || presence_penalty > 0.0f0)
        seen = Set{Int}()
        for tok in recent_tokens
            push!(seen, tok)
        end
        for i in eachindex(scaled)
            if i in seen
                scaled[i] -= presence_penalty
            end
        end
    end

    # Apply repetition penalty (from CTRL paper)
    if recent_tokens !== nothing && repetition_penalty != 1.0f0
        for tok in recent_tokens
            if tok >= 1 && tok <= length(scaled)
                if scaled[tok] > 0.0f0
                    scaled[tok] /= repetition_penalty
                else
                    scaled[tok] *= repetition_penalty
                end
            end
        end
    end

    # Apply temperature
    scaled ./= temperature

    # Top-k filtering
    if top_k > 0
        sorted_idx = sortperm(scaled; rev=true)
        k = min(top_k, length(scaled))
        cutoff = scaled[sorted_idx[k]]
        for i in eachindex(scaled)
            if scaled[i] < cutoff
                scaled[i] = -Inf32
            end
        end
    end

    # Top-p (nucleus) filtering
    if top_p > 0.0f0 && top_p < 1.0f0
        sorted_idx = sortperm(scaled; rev=true)
        cumprob = 0.0f0
        m = maximum(scaled)
        exp_scores = exp.(scaled .- m)
        total = sum(exp_scores)
        cutoff_val = -Inf32
        for i in sorted_idx
            cumprob += exp_scores[i] / total
            if cumprob > top_p
                cutoff_val = scaled[i]
                break
            end
        end
        for i in eachindex(scaled)
            if scaled[i] < cutoff_val
                scaled[i] = -Inf32
            end
        end
    end

    # Softmax
    m = maximum(scaled)
    if isfinite(m)
        exp_scores = exp.(scaled .- m)
    else
        exp_scores = zeros(Float32, length(scaled))
        exp_scores[argmax(scaled)] = 1.0f0
    end
    probs = exp_scores ./ sum(exp_scores)

    # Multinomial sampling
    r = rand(Float32)
    cumsum = 0.0f0
    for i in eachindex(probs)
        cumsum += probs[i]
        if r <= cumsum
            return i
        end
    end
    return length(probs)
end

"""
    prefill!(engine, model, tokens; seq_idx=1)

Process all tokens through the model, writing K/V to the paged cache.
Call this before starting autoregressive generation.

Returns the hidden state after the final layer norm.
"""
function prefill!(engine::PagedEngine, model::PagedGPT2, tokens::Vector{Int}; seq_idx::Int=1)
    # Free any existing blocks for this sequence
    if engine.context_lengths[seq_idx] > 0
        free_seq_blocks!(engine, seq_idx)
    end

    seq_len = length(tokens)

    # Allocate blocks for the full context window (not just the prompt)
    # This ensures decode_step! can write K/V for future tokens without re-allocation
    max_context = Int(engine.max_seq_len)
    allocate_seq_blocks!(engine, seq_idx, max_context)

    # Embed all tokens
    hidden = _embed_tokens(model, tokens)

    # Run through all transformer layers
    for layer_idx in 1:model.num_layers
        hidden = forward_layer!(model, engine, hidden, seq_idx, 0, layer_idx)
    end

    # Final layer norm
    hidden = model.ln_final(hidden)

    return hidden
end

"""
    decode_step!(engine, model, history_tokens; seq_idx=1, temperature=0.8, top_k=40)

Run one autoregressive decode step:
  1. Embed the last token
  2. Run through all layers with paged attention
  3. Sample the next token from logits

Returns the sampled token ID.
"""
function decode_step!(
    engine::PagedEngine,
    model::PagedGPT2,
    history_tokens::Vector{Int};
    seq_idx::Int=1,
    temperature::Float32=0.8f0,
    top_k::Int=40,
    top_p::Float32=0.9f0,
    repetition_penalty::Float32=1.1f0,
    freq_penalty::Float32=0.1f0,
    presence_penalty::Float32=0.1f0,
    generated_start::Int=1,
)
    last_token = history_tokens[end]
    pos = length(history_tokens) - 1  # 0-indexed position

    # Embed the last token
    hidden = _embed_single_token(model, last_token; pos=pos)

    # Run through all transformer layers
    for layer_idx in 1:model.num_layers
        block = model.blocks[layer_idx]

        # Pre-norm + attention
        h_norm = block.ln1(hidden)
        h_attn = _decode_attention_step!(model, engine, block.attn, h_norm, seq_idx, pos, layer_idx)
        hidden = hidden .+ h_attn

        # Pre-norm + FFN
        h_norm = block.ln2(hidden)
        h_ffn = block.ffn_down(gelu.(block.ffn_up(h_norm)))
        hidden = hidden .+ h_ffn
    end

    # Final layer norm
    hidden = model.ln_final(hidden)

    # LM head → logits
    logits = model.lm_head(hidden)  # [vocab_size, 1]

    # Recent tokens for repetition penalty (last 256 tokens)
    recent = history_tokens[max(1, generated_start):end]

    return _sample_token(logits[:, 1];
        temperature=temperature, top_k=top_k, top_p=top_p,
        repetition_penalty=repetition_penalty, recent_tokens=recent,
        freq_penalty=freq_penalty, presence_penalty=presence_penalty,
    )
end
