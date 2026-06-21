# Interactive chat with PagedGPT2 using paged attention
# Usage: julia --project=. chat.jl

using JuliaPagedAttn

# ============================================================
# Configuration
# ============================================================
const MAX_CONTEXT = 1024
const MAX_NEW_TOKENS = 150
const TEMPERATURE = 0.7f0
const TOP_K = 50
const TOP_P = 0.9f0
const REPETITION_PENALTY = 1.2f0
const FREQ_PENALTY = 0.1f0
const PRESENCE_PENALTY = 0.1f0
const EOS_TOKEN = 50257  # GPT-2 EOS token (1-indexed)

# ============================================================
# Load model
# ============================================================
function count_params(m::PagedGPT2)
    c = length(m.token_embed) + length(m.pos_embed)
    for b in m.blocks
        c += length(b.ln1.weight) + length(b.ln1.bias)
        c += length(b.attn.q_proj.weight) + length(b.attn.q_proj.bias)
        c += length(b.attn.k_proj.weight) + length(b.attn.k_proj.bias)
        c += length(b.attn.v_proj.weight) + length(b.attn.v_proj.bias)
        c += length(b.attn.o_proj.weight) + length(b.attn.o_proj.bias)
        c += length(b.ln2.weight) + length(b.ln2.bias)
        c += length(b.ffn_up.weight) + length(b.ffn_up.bias)
        c += length(b.ffn_down.weight) + length(b.ffn_down.bias)
    end
    c += length(m.ln_final.weight) + length(m.ln_final.bias)
    c += length(m.lm_head.weight) + length(m.lm_head.bias)
    return c
end

println("=" ^ 60)
println("  JuliaPagedAttn Chat")
println("=" ^ 60)

use_real_weights = isfile("gpt2_small.safetensors")

if use_real_weights
    println("\nLoading GPT-2 small (124M params)...")
    model = PagedGPT2(50257;
        embed_dim=768, num_heads=12, num_kv_heads=12,
        max_seq_len=MAX_CONTEXT, num_layers=12,
    )
    weights = load_gpt2_weights("gpt2_small.safetensors")
    load_gpt2!(model, weights)
    tokenizer = load_gpt2_tokenizer("gpt2_vocab.json", "gpt2_merges.txt")
    println("Model loaded ($(count_params(model)) params)")
else
    println("\nNo GPT-2 weights found. Using random-weight model (nonsense output).")
    println("To use real weights, run: python tools/convert_gpt2.py")
    vocab_size = 50257
    tokenizer = create_demo_tokenizer()
    model = PagedGPT2(vocab_size;
        embed_dim=128, num_heads=4, num_kv_heads=2,
        max_seq_len=MAX_CONTEXT, num_layers=2,
    )
end

# ============================================================
# Create paged engine
# ============================================================
head_dim = model.head_dim
num_heads = model.num_heads
num_kv_heads = model.num_kv_heads
num_layers = model.num_layers
block_size = 16
max_blocks = cld(MAX_CONTEXT, block_size) + 16

engine = PagedEngine(
    head_dim, num_heads, num_kv_heads,
    MAX_CONTEXT, num_layers,
    block_size, max_blocks, 4,
)

println("Engine: $(engine.block_manager.num_blocks) blocks, block_size=$(block_size)")

# ============================================================
# Chat loop - incremental KV cache
# ============================================================
history_tokens = Int[]

println("\nCommands: 'quit' to exit, 'clear' to reset conversation")
println("-" ^ 60)

while true
    print("\033[1;32mYou: \033[0m")
    flush(stdout)
    input = readline()

    stripped = strip(input)
    stripped == "quit" && break
    if stripped == "clear"
        global history_tokens = Int[]
        free_all_blocks!(engine)
        println("[Conversation reset]")
        continue
    end
    isempty(stripped) && continue

    # Format user turn
    if use_real_weights
        user_text = "User: " * stripped * "\nAssistant: "
    else
        user_text = stripped
    end
    user_tokens = encode_gpt2(tokenizer, user_text)
    append!(history_tokens, user_tokens)

    # Trim if over context limit
    if length(history_tokens) > MAX_CONTEXT - MAX_NEW_TOKENS
        cut = MAX_CONTEXT - MAX_NEW_TOKENS
        global history_tokens = history_tokens[end-cut+1:end]
        free_all_blocks!(engine)
    end

    # Prefill: write all history to KV cache
    prefill!(engine, model, history_tokens; seq_idx=1)

    # Decode: stream tokens
    print("\033[1;34mAssistant: \033[0m")
    flush(stdout)

    generated_start = length(history_tokens) + 1

    for step in 1:MAX_NEW_TOKENS
        next_token = decode_step!(engine, model, history_tokens;
            seq_idx=1,
            temperature=TEMPERATURE,
            top_k=TOP_K,
            top_p=TOP_P,
            repetition_penalty=REPETITION_PENALTY,
            freq_penalty=FREQ_PENALTY,
            presence_penalty=PRESENCE_PENALTY,
            generated_start=generated_start,
        )

        # EOS check
        if next_token == EOS_TOKEN
            break
        end

        # Decode and print
        if use_real_weights
            text = decode_gpt2(tokenizer, [next_token])
        else
            text = decode(tokenizer, [next_token])
        end
        print(text)
        flush(stdout)

        push!(history_tokens, next_token)
    end
    println()
end

println("\nGoodbye!")
