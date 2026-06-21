"""
Simple character-level tokenizer for demo purposes.
Supports encoding text to token IDs and decoding token IDs to text.
"""

"""
    CharTokenizer

Character-level tokenizer with a fixed vocabulary.
"""
struct CharTokenizer
    char_to_id::Dict{Char, Int}
    id_to_char::Dict{Int, Char}
    vocab_size::Int
    unk_id::Int
    bos_id::Int
    eos_id::Int
end

"""
    CharTokenizer(texts::Vector{<:AbstractString})

Build a character vocabulary from a collection of texts.
"""
function CharTokenizer(texts::Vector{<:AbstractString})
    chars = Set{Char}()
    for text in texts
        for c in text
            push!(chars, c)
        end
    end

    sorted_chars = sort(collect(chars))
    char_to_id = Dict{Char, Int}()
    id_to_char = Dict{Int, Char}()

    # Special tokens: 1=UNK, 2=BOS, 3=EOS
    id_to_char[1] = '<'
    id_to_char[2] = '['
    id_to_char[3] = ']'
    char_to_id['<'] = 1
    char_to_id['['] = 2
    char_to_id[']'] = 3

    for (i, c) in enumerate(sorted_chars)
        id = i + 3
        char_to_id[c] = id
        id_to_char[id] = c
    end

    vocab_size = length(char_to_id) + 3  # +1 for 1-based indexing safety

    CharTokenizer(char_to_id, id_to_char, vocab_size, 1, 2, 3)
end

"""
    encode(tokenizer, text) -> Vector{Int}

Encode a string to token IDs.
"""
function encode(tok::CharTokenizer, text::AbstractString)::Vector{Int}
    tokens = Int[tok.bos_id]
    for c in text
        if haskey(tok.char_to_id, c)
            push!(tokens, tok.char_to_id[c])
        else
            push!(tokens, tok.unk_id)
        end
    end
    push!(tokens, tok.eos_id)
    return tokens
end

"""
    decode(tokenizer, tokens) -> String

Decode token IDs to a string (strips special tokens).
"""
function decode(tok::CharTokenizer, tokens::AbstractVector{Int})::String
    chars = Char[]
    for t in tokens
        if t == tok.bos_id || t == tok.eos_id || t == tok.unk_id
            continue
        end
        if haskey(tok.id_to_char, t)
            push!(chars, tok.id_to_char[t])
        end
    end
    return String(chars)
end

"""
    Simple tokenizer for GPT-2 style byte-pair encoding (placeholder).
    For the demo, we use character-level. For real GPT-2, load a proper tokenizer.
"""
function create_demo_tokenizer()
    sample_texts = [
        "hello world",
        "the quick brown fox",
        "julia is great for scientific computing",
        "attention is all you need",
        "paged attention enables efficient memory management",
    ]
    return CharTokenizer(sample_texts)
end
