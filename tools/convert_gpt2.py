"""
GPT-2 Weight Converter Script (run with Python + transformers)

Usage:
    pip install transformers safetensors torch
    python convert_gpt2.py

Downloads GPT-2 small weights and tokenizer, saves as:
    gpt2_small.safetensors  (weights)
    gpt2_vocab.json          (vocabulary)
    gpt2_merges.txt          (BPE merge rules)
"""
import os
import sys
import json
import struct
import numpy as np

try:
    from transformers import GPT2Tokenizer, GPT2Model
    import torch
except ImportError:
    print("Install dependencies: pip install transformers safetensors torch")
    sys.exit(1)

def convert():
    print("Loading GPT-2 tokenizer...")
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")

    print("Loading GPT-2 model...")
    model = GPT2Model.from_pretrained("gpt2")
    model.eval()

    # Save vocabulary
    print("Saving vocabulary...")
    vocab = tokenizer.get_vocab()
    with open("gpt2_vocab.json", "w") as f:
        json.dump(vocab, f)

    # Save merges
    print("Saving merge rules...")
    merges = getattr(tokenizer, '_merges', None)
    with open("gpt2_merges.txt", "w", encoding="utf-8") as f:
        f.write("# GPT-2 BPE merges\n")
        if isinstance(merges, list):
            for m in merges:
                if isinstance(m, tuple) and len(m) == 2:
                    f.write(f"{m[0]} {m[1]}\n")
                else:
                    f.write(f"{m}\n")

    # Save weights as safetensors
    print("Saving weights as safetensors...")
    state_dict = model.state_dict()

    # Build header
    header = {}
    offset = 0
    tensors = {}

    for name, param in state_dict.items():
        arr = param.detach().cpu().numpy().astype(np.float16)
        nbytes = arr.nbytes
        header[name] = {
            "dtype": "F16",
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + nbytes],
        }
        tensors[name] = arr
        offset += nbytes

    # Write safetensors
    header_json = json.dumps(header).encode("utf-8")
    with open("gpt2_small.safetensors", "wb") as f:
        f.write(struct.pack("<Q", len(header_json)))
        f.write(header_json)
        for name in header:
            f.write(tensors[name].tobytes())

    print(f"Saved {len(header)} tensors to gpt2_small.safetensors")
    print(f"Vocabulary: {len(vocab)} tokens")
    print(f"Merge rules: {len(merges)}")
    print("Done! Copy these files to your Julia project directory.")

if __name__ == "__main__":
    convert()
