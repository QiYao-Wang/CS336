from bpe_tokenizer import train_bpe
import time

import json
import os

# import pandas as pd

def to_str(obj):
    if isinstance(obj, bytes):
        return obj.decode("utf-8", errors="replace")
    if isinstance(obj, dict):
        return {to_str(k): to_str(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_str(i) for i in obj]
    return obj

def save_vocab_and_merges(vocab, merges, output_dir):
    vocab_file = os.path.join(output_dir, "vocab-tiny.json")
    merges_file = os.path.join(output_dir, "merges-tiny.json")

    vocab = to_str(vocab)
    merges = to_str(merges)

    with open(vocab_file, "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False, indent=2)

    with open(merges_file, "w", encoding="utf-8") as f:
        json.dump(merges, f, ensure_ascii=False, indent=2)

if __name__ == '__main__':
    input_path = "/home/wqy/CS336/data/TinyStoriesV2-GPT4-train.txt"
    vocab_size = 10000
    special_tokens = ["<|endoftext|>"]

    output_dir = "/home/wqy/CS336/assignment1-basics/cs336_basics/BPE_Tokenizer"

    print(f"Begin to tokenize {input_path}")

    vocab, merges = train_bpe(input_path=input_path, vocab_size=vocab_size, special_tokens=special_tokens, num_processes=16)

    print(f"Save tokenizer")

    save_vocab_and_merges(vocab, merges, output_dir)