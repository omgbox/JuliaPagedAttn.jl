# End-to-end demo: build a PagedGPT2 model, encode text, generate tokens.
# Usage: julia --project=. demo.jl
using JuliaPagedAttn

println("=" ^ 60)
println("  JuliaPagedAttn End-to-End Demo")
println("=" ^ 60)

# ============================================================
# 1. Create tokenizer
# ============================================================
println("\n--- Step 1: Create tokenizer ---")
tokenizer = create_demo_tokenizer()
println("Vocab size: $(tokenizer.vocab_size)")

# ============================================================
# 2. Create model
# ============================================================
println("\n--- Step 2: Create PagedGPT2 model ---")

function count_params(model::PagedGPT2)
    count = 0
    count += length(model.token_embed)
    count += length(model.pos_embed)
    for block in model.blocks
        count += length(block.ln1.weight) + length(block.ln1.bias)
        count += length(block.attn.q_proj.weight) + length(block.attn.q_proj.bias)
        count += length(block.attn.k_proj.weight) + length(block.attn.k_proj.bias)
        count += length(block.attn.v_proj.weight) + length(block.attn.v_proj.bias)
        count += length(block.attn.o_proj.weight) + length(block.attn.o_proj.bias)
        count += length(block.ln2.weight) + length(block.ln2.bias)
        count += length(block.ffn_up.weight) + length(block.ffn_up.bias)
        count += length(block.ffn_down.weight) + length(block.ffn_down.bias)
    end
    count += length(model.ln_final.weight) + length(model.ln_final.bias)
    count += length(model.lm_head.weight) + length(model.lm_head.bias)
    return count
end

model = PagedGPT2(
    tokenizer.vocab_size;
    embed_dim=64,
    num_heads=4,
    num_kv_heads=2,
    max_seq_len=256,
    num_layers=2,
)
println("Model created:")
println("  Vocab: $(model.vocab_size)")
println("  Embed dim: $(model.embed_dim)")
println("  Heads: $(model.num_heads) query, $(model.num_kv_heads) KV (GQA)")
println("  Layers: $(model.num_layers)")
println("  Head dim: $(model.head_dim)")
println("  Total parameters: ~$(count_params(model))")

# ============================================================
# 3. Create paged engine
# ============================================================
println("\n--- Step 3: Create paged engine ---")
engine = PagedEngine(
    model.head_dim,
    model.num_heads,
    model.num_kv_heads,
    model.max_seq_len,
    model.num_layers,
    16,   # block_size
    128,  # num_blocks
    4,    # max_sequences
)
println("Engine created:")
println("  Block size: $(engine.block_manager.block_size)")
println("  Total blocks: $(engine.block_manager.num_blocks)")
println("  Free blocks: $(free_block_count(engine.block_manager))")

# ============================================================
# 4. Encode prompt
# ============================================================
println("\n--- Step 4: Encode prompt ---")
prompt = "hello"
prompt_tokens = encode(tokenizer, prompt)
println("Prompt: \"$prompt\"")
println("Tokens: $prompt_tokens")

# ============================================================
# 5. Generate
# ============================================================
println("\n--- Step 5: Generate tokens ---")
println("Generating with temperature=0.8, top_k=10...")

generated_tokens = generate(
    model, engine, prompt_tokens;
    max_new_tokens=20,
    temperature=0.8f0,
    top_k=10,
)

# ============================================================
# 6. Decode output
# ============================================================
println("\n--- Step 6: Decode output ---")
generated_text = decode(tokenizer, generated_tokens)
println("Generated: \"$generated_text\"")
println("Token count: $(length(generated_tokens))")

# ============================================================
# 7. Verify engine state
# ============================================================
println("\n--- Step 7: Verify engine state ---")
println("Context length: $(engine.context_lengths[1])")
println("Free blocks remaining: $(free_block_count(engine.block_manager))")

# ============================================================
# 8. Test CoW: share prefix between two sequences
# ============================================================
println("\n--- Step 8: CoW prefix sharing ---")
allocate_seq_blocks!(engine, 2, 10)

mgr = engine.block_manager
num_blocks_needed = cld(Int(engine.context_lengths[1]), Int(engine.block_manager.block_size))
for b in 1:num_blocks_needed
    old_block = engine.block_table[b, 1]
    new_block = cow_fork!(mgr, old_block)
    if new_block != old_block
        copy_block_data!(
            engine.K_cache, engine.V_cache,
            old_block, new_block, 1,
            Int(engine.head_dim),
            Int(engine.block_manager.block_size),
            Int(engine.num_kv_heads),
        )
    end
    engine.block_table[b, 2] = new_block
end
engine.context_lengths[2] = 10

println("Seq 1 blocks: $(engine.block_table[1:cld(Int(engine.context_lengths[1]), Int(engine.block_manager.block_size)), 1])")
println("Seq 2 blocks: $(engine.block_table[1:cld(Int(engine.context_lengths[2]), Int(engine.block_manager.block_size)), 2])")
println("Free blocks: $(free_block_count(engine.block_manager))")

free_seq_blocks!(engine, 1)
free_seq_blocks!(engine, 2)
println("After cleanup, free blocks: $(free_block_count(engine.block_manager))")

println("\n" * "=" ^ 60)
println("  Demo complete!")
println("=" ^ 60)
