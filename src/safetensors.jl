"""
Safetensors reader for loading pre-trained weights.
Safetensors is a simple format: 8-byte header length + JSON header + raw tensor data.
"""

"""
    SafetensorHeader

Metadata from a safetensors file: tensor names, shapes, dtypes, offsets.
"""
struct TensorInfo
    dtype::String
    shape::Vector{Int}
    data_offsets::Tuple{Int, Int}
end

struct SafetensorHeader
    tensors::Dict{String, TensorInfo}
end

"""
    read_safetensors(path) -> (header, data_bytes)

Read a safetensors file. Returns the parsed header and raw tensor data.
"""
function read_safetensors(path::AbstractString)
    open(path, "r") do io
        # Read header length (8 bytes, little-endian UInt64)
        header_len_bytes = read(io, 8)
        header_len = reinterpret(UInt64, header_len_bytes)[1]

        # Read JSON header
        header_json = String(read(io, Int(header_len)))

        # Parse JSON
        header_dict = JSON.parse(header_json)

        # Read tensor data
        data = read(io)

        # Parse tensor info
        tensors = Dict{String, TensorInfo}()
        for (name, info) in header_dict
            if name == "__metadata__"
                continue
            end
            dtype = info["dtype"]
            shape = info["shape"]
            offsets = info["data_offsets"]
            tensors[name] = TensorInfo(dtype, shape, (offsets[1]+1, offsets[2]))
        end

        return SafetensorHeader(tensors), data
    end
end

"""
    load_tensor(header, data, name) -> Array{Float32}

Load a named tensor from safetensors data, converting to Float32.
"""
function load_tensor(header::SafetensorHeader, data::Vector{UInt8}, name::AbstractString)
    info = header.tensors[name]
    start_idx, end_idx = info.data_offsets
    raw_bytes = data[start_idx:end_idx]

    # Determine element type and reshape
    if info.dtype == "F32" || info.dtype == "F32"
        arr = reinterpret(Float32, raw_bytes)
    elseif info.dtype == "F16"
        arr = Float32.(reinterpret(Float16, raw_bytes))
    elseif info.dtype == "BF16"
        # BFloat16: promote to Float32
        n = length(raw_bytes) ÷ 2
        f32_arr = Vector{Float32}(undef, n)
        for i in 1:n
            lo = raw_bytes[2*i-1]
            hi = raw_bytes[2*i]
            # BFloat16 -> Float32: shift left by 16 bits
            bits = UInt32(hi) << 16 | UInt32(lo) << 0  # No, BF16 is high 16 bits
            # Actually BF16 is stored as: high byte first in memory
            bits = UInt32(lo) << 16 | UInt32(hi) << 0  # Wait, need to check endianness
            # Safetensors stores BF16 in native byte order
            # BF16 = high 16 bits of Float32
            bits = UInt32(lo) | (UInt32(hi) << 8)
            bits <<= 16  # Shift to upper 16 bits of Float32
            f32_arr[i] = reinterpret(Float32, bits)
        end
        arr = f32_arr
    elseif info.dtype == "I64"
        arr = Float32.(reinterpret(Int64, raw_bytes))
    elseif info.dtype == "I32"
        arr = Float32.(reinterpret(Int32, raw_bytes))
    else
        error("Unsupported dtype: $(info.dtype)")
    end

    # Safetensors stores tensors in row-major (C) order (PyTorch convention).
    # Julia's reshape uses column-major (Fortran) order.
    # For 2D+ tensors, reshape with reversed dims then permutedims to get correct layout.
    shape = info.shape
    if length(shape) >= 2
        return permutedims(reshape(arr, reverse(shape)...))
    else
        return reshape(arr, shape...)
    end
end

"""
    load_gpt2_weights(path::AbstractString; dtype=Float32) -> Dict{String, Array}

Load all tensors from a safetensors file into a dictionary.
"""
function load_gpt2_weights(path::AbstractString)
    header, data = read_safetensors(path)
    weights = Dict{String, Array{Float32}}()
    for name in keys(header.tensors)
        weights[name] = load_tensor(header, data, name)
    end
    return weights
end
