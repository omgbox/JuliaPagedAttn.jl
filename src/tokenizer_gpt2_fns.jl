# GPT-2 BPE Tokenizer - load functions

mutable struct GPT2Tokenizer
    vocab::Dict{String, Int}
    id_to_token::Dict{Int, String}
    merges::Vector{Tuple{String, String}}
    merge_rank::Dict{Tuple{String, String}, Int}
    vocab_size::Int
    bos_id::Int
    eos_id::Int
end

function load_gpt2_tokenizer(vocab_path, merges_path)
    vocab_json = read(vocab_path, String)
    vocab_raw = JSON.parse(vocab_json)
    vocab = Dict{String, Int}()
    id_to_token = Dict{Int, String}()
    for (k, v) in vocab_raw
        tid = Int(v) + 1
        vocab[string(k)] = tid
        id_to_token[tid] = string(k)
    end

    merge_lines = readlines(merges_path)
    merges = Tuple{String, String}[]
    merge_rank = Dict{Tuple{String, String}, Int}()
    rank = 0
    for line in merge_lines
        line = strip(line)
        if isempty(line) || startswith(line, "#")
            continue
        end
        parts = split(line, " ", limit=2)
        if length(parts) == 2
            pair = (String(parts[1]), String(parts[2]))
            push!(merges, pair)
            merge_rank[pair] = rank
            rank += 1
        end
    end

    vs = length(vocab)
    GPT2Tokenizer(vocab, id_to_token, merges, merge_rank, vs, vs, vs)
end

function bpe_encode(tok::GPT2Tokenizer, word::AbstractString)
    chars = [string(c) for c in word]
    if length(chars) <= 1
        return chars
    end

    while true
        best_rank = typemax(Int)
        best_idx = 0

        for i in 1:length(chars)-1
            pair = (chars[i], chars[i+1])
            r = get(tok.merge_rank, pair, typemax(Int))
            if r < best_rank
                best_rank = r
                best_idx = i
            end
        end

        if best_rank == typemax(Int)
            break
        end

        merged = chars[best_idx] * chars[best_idx+1]
        new_chars = String[]
        i = 1
        while i <= length(chars)
            if i < length(chars) && i == best_idx
                push!(new_chars, merged)
                i += 2
            else
                push!(new_chars, chars[i])
                i += 1
            end
        end
        chars = new_chars

        if length(chars) == 1
            break
        end
    end

    return chars
end

function encode_gpt2(tok::GPT2Tokenizer, text)
    words = pretokenize_gpt2(text)
    ids = Int[]

    for word in words
        word_bpe = bpe_encode(tok, word)
        for w in word_bpe
            if haskey(tok.vocab, w)
                push!(ids, tok.vocab[w])
            else
                for c in w
                    cs = string(c)
                    if haskey(tok.vocab, cs)
                        push!(ids, tok.vocab[cs])
                    end
                end
            end
        end
    end

    return ids
end

function pretokenize_gpt2(text::AbstractString)
    words = String[]
    i = 1
    n = length(text)
    first_word = true

    while i <= n
        c = text[i]

        if c == ' '
            j = i
            while j <= n && text[j] == ' '
                j += 1
            end
            i = j
            if i <= n
                first_word = false
            end
        elseif isletter(c) || c == '_' || c == '\''
            j = i
            while j <= n
                cj = text[j]
                if isletter(cj) || cj == '_' || cj == '\''
                    j += 1
                else
                    break
                end
            end
            word = text[i:j-1]
            if !first_word
                word = "\u0120" * word
            end
            first_word = false
            push!(words, word)
            i = j
        elseif isdigit(c)
            j = i
            while j <= n && isdigit(text[j])
                j += 1
            end
            word = text[i:j-1]
            if !first_word
                word = "\u0120" * word
            end
            first_word = false
            push!(words, word)
            i = j
        else
            word = string(c)
            if !first_word && c != ' '
                word = "\u0120" * word
            end
            first_word = false
            push!(words, word)
            i += 1
        end
    end

    return words
end

function decode_gpt2(tok::GPT2Tokenizer, ids)
    parts = String[]
    for id in ids
        if haskey(tok.id_to_token, id)
            push!(parts, tok.id_to_token[id])
        end
    end
    text = join(parts)
    text = replace(text, "\u0120" => " ")
    text = replace(text, "\u010a" => "\n")
    text = replace(text, "\u010d" => "\r")
    text = replace(text, "\u0118" => "\t")
    return text
end
