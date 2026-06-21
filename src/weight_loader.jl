"""
GPT-2 weight loading: maps HuggingFace weight names to PagedGPT2 model structure.

HuggingFace GPT-2 weight shapes (all stored as [in, out] or 1D):
  wte.weight                        -> token embedding [vocab_size, embed_dim]
  wpe.weight                        -> position embedding [max_pos, embed_dim]
  h.{i}.ln_1.weight/bias           -> layer norm [embed_dim] (1D)
  h.{i}.attn.c_attn.weight/bias    -> fused QKV [embed_dim, 3*embed_dim] / [3*embed_dim]
  h.{i}.attn.c_proj.weight/bias    -> output projection [embed_dim, embed_dim] / [embed_dim]
  h.{i}.ln_2.weight/bias           -> layer norm [embed_dim]
  h.{i}.mlp.c_fc.weight/bias       -> FFN up [embed_dim, 4*embed_dim] / [4*embed_dim]
  h.{i}.mlp.c_proj.weight/bias     -> FFN down [4*embed_dim, embed_dim] / [embed_dim]
  ln_f.weight/bias                 -> final layer norm [embed_dim]

Our model convention:
  Linear.weight: [out_features, in_features]  (we compute weight * x)
  token_embed:   [vocab_size, embed_dim]      (row lookup by token ID)
  pos_embed:     [max_seq_len, embed_dim]     (row lookup by position)
  LayerNorm:     weight/bias are [dim, 1]
"""

function load_gpt2!(model::PagedGPT2, weights::Dict{String, Array{Float32}})
    # Token embedding: HF [vocab, embed] == ours [vocab, embed], no transpose needed
    if haskey(weights, "wte.weight")
        model.token_embed .= weights["wte.weight"]
    end

    # Position embedding: HF [max_pos, embed] == ours [max_pos, embed], no transpose needed
    if haskey(weights, "wpe.weight")
        model.pos_embed .= weights["wpe.weight"]
    end

    # Transformer blocks
    for (i, block) in enumerate(model.blocks)
        idx = i - 1  # 0-indexed in HuggingFace
        prefix = "h.$idx"

        # Layer norm 1
        load_layer_norm!(block.ln1, weights, "$prefix.ln_1")

        # Attention: fused QKV
        load_fused_qkv!(block.attn, weights, "$prefix.attn.c_attn")

        # Output projection
        load_linear_transposed!(block.attn.o_proj, weights, "$prefix.attn.c_proj")

        # Layer norm 2
        load_layer_norm!(block.ln2, weights, "$prefix.ln_2")

        # FFN up
        load_linear_transposed!(block.ffn_up, weights, "$prefix.mlp.c_fc")

        # FFN down
        load_linear_transposed!(block.ffn_down, weights, "$prefix.mlp.c_proj")
    end

    # Final layer norm
    load_layer_norm!(model.ln_final, weights, "ln_f")

    # LM head: tied with token embedding in GPT-2
    # HF wte.weight [vocab, embed] == our lm_head.weight [vocab, embed]
    if haskey(weights, "wte.weight")
        model.lm_head.weight .= weights["wte.weight"]
    end

    return model
end

function load_layer_norm!(ln::LayerNorm, weights::Dict{String, Array{Float32}}, prefix::AbstractString)
    w_key = "$prefix.weight"
    b_key = "$prefix.bias"
    if haskey(weights, w_key)
        ln.weight .= reshape(weights[w_key], :, 1)
    end
    if haskey(weights, b_key)
        ln.bias .= reshape(weights[b_key], :, 1)
    end
end

"""
Load a linear layer, transposing HF [in, out] → our [out, in].
"""
function load_linear_transposed!(lin::Linear, weights::Dict{String, Array{Float32}}, prefix::AbstractString)
    w_key = "$prefix.weight"
    b_key = "$prefix.bias"
    if haskey(weights, w_key)
        lin.weight .= permutedims(weights[w_key])
    end
    if haskey(weights, b_key)
        lin.bias .= weights[b_key]
    end
end

"""
Load fused QKV projection from HuggingFace format.
HF: c_attn.weight is [embed_dim, 3*embed_dim] (input dim first)
Split into Q, K, V along columns, then transpose each to [out, in].
"""
function load_fused_qkv!(attn::PagedMultiHeadAttention, weights::Dict{String, Array{Float32}}, prefix::AbstractString)
    w_key = "$prefix.weight"
    b_key = "$prefix.bias"

    if haskey(weights, w_key)
        fused_w = weights[w_key]  # [embed_dim, 3*embed_dim]
        embed_dim = size(fused_w, 1)  # = 768

        # Split columns: Q=[.., 1:embed_dim], K=[.., embed_dim+1:2*embed_dim], V=[.., 2*embed_dim+1:end]
        q_cols = 1:embed_dim
        k_cols = embed_dim+1:2*embed_dim
        v_cols = 2*embed_dim+1:3*embed_dim

        # Each slice is [embed_dim, embed_dim] in HF format [in, out]
        # Our Linear needs [out, in], so transpose
        attn.q_proj.weight .= permutedims(fused_w[:, q_cols])
        attn.k_proj.weight .= permutedims(fused_w[:, k_cols])
        attn.v_proj.weight .= permutedims(fused_w[:, v_cols])
    end

    if haskey(weights, b_key)
        fused_b = weights[b_key]  # [3*embed_dim]
        embed_dim = length(fused_b) ÷ 3

        attn.q_proj.bias .= fused_b[1:embed_dim]
        attn.k_proj.bias .= fused_b[embed_dim+1:2*embed_dim]
        attn.v_proj.bias .= fused_b[2*embed_dim+1:3*embed_dim]
    end
end
