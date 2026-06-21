module JuliaPagedAttn

using LoopVectorization
using Polyester
using LinearAlgebra
using Base.Threads
using JSON

export PagedEngine, UnifiedCacheManager, KernelConfig
export allocate_blocks!, free_blocks!, cow_fork!, allocate_seq_blocks!, free_seq_blocks!, free_all_blocks!
export free_block_count, copy_block_data!, ref_count, write_kv_cache!
export paged_attention_cpu!, DEFAULT_CONFIG, NAIVE_CONFIG, AGGRESSIVE_CONFIG
export RequestScheduler, submit_request!, step!

# Model exports
export PagedGPT2, PagedTransformerBlock, PagedMultiHeadAttention
export generate, prefill!, decode_step!
export CharTokenizer, encode, decode, create_demo_tokenizer

# Weight loading exports
export load_gpt2_weights, load_gpt2!, load_gpt2_tokenizer
export GPT2Tokenizer, encode_gpt2, decode_gpt2

include("block_manager.jl")
include("prefetch.jl")
include("cache_layout.jl")
include("kernels.jl")
include("scheduler.jl")
include("tokenizer.jl")
include("model.jl")
include("safetensors.jl")
include("weight_loader.jl")
include("tokenizer_gpt2.jl")
include("tokenizer_gpt2_fns.jl")

end
