import regex as re
import os
from multiprocessing import Pool
from typing import BinaryIO
from collections import defaultdict
import time

def find_chunk_boundaries(
    file: BinaryIO,
    desired_num_chunks: int,
    split_special_token: bytes,
) -> list[int]:
    """
    Chunk the file into parts that can be counted independently.
    May return fewer chunks if the boundaries end up overlapping.
    """
    assert isinstance(split_special_token, bytes), "Must represent special token as a bytestring"

    # Get total file size in bytes
    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)

    chunk_size = file_size // desired_num_chunks

    # Initial guesses for chunk boundary locations, uniformly spaced
    # Chunks start on previous index, don't include last index
    chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
    chunk_boundaries[-1] = file_size

    mini_chunk_size = 4096  # Read ahead by 4k bytes at a time

    for bi in range(1, len(chunk_boundaries) - 1):
        initial_position = chunk_boundaries[bi]
        file.seek(initial_position)  # Start at boundary guess
        while True:
            mini_chunk = file.read(mini_chunk_size)  # Read a mini chunk

            # If EOF, this boundary should be at the end of the file
            if mini_chunk == b"":
                chunk_boundaries[bi] = file_size
                break

            # Find the special token in the mini chunk
            found_at = mini_chunk.find(split_special_token)
            if found_at != -1:
                chunk_boundaries[bi] = initial_position + found_at
                break
            initial_position += mini_chunk_size

    # Make sure all boundaries are unique, but might be fewer than desired_num_chunks
    return sorted(set(chunk_boundaries))

def process_chunk(args: tuple[str, int, int, list[str]]) -> list[list[bytes]]:
    input_path, start, end, special_tokens = args
    """
    Processing a chunk of the input file
    returns byte pair frequency counts
    
    Args:
        input_path (str): the path of input file
        start (int): the start byte offset of the chunk
        end (int): the end byte offset of the chunk
        special_tokens (list[bytes]): the list of special tokens that should not be merged 
    
    Returns:
        pre_token_bytes (list[list[bytes]])
            list of tokens, each token is a list of bytes
    """

    with open(input_path, "rb") as file:
        file.seek(start)
        chunk = file.read(end - start).decode("utf-8", errors="ignore")

    """1. Remove special tokens
    Construct Regrex Pattern
    | means or
    re.escape(tok) escape each special character
    """
    pattern = "|".join(re.escape(tok) for tok in special_tokens)
    documents = re.split(pattern, chunk)

    """2. Pre-Tokenize and count byte pair frequencies"""
    pre_tokens_bytes: list[list[bytes]] = []
    PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
    COMPILED_PAT = re.compile(PAT)

    for doc in documents:
        tokens = [match.group(0).encode("utf-8") for match in COMPILED_PAT.finditer(doc)]
        for token in tokens:
            token_bytes = [bytes([b]) for b in token]
            pre_tokens_bytes.append(token_bytes)

    return pre_tokens_bytes


def train_bpe(
        input_path: str,
        vocab_size: int,
        special_tokens: list[str],
        num_processes: int = 16
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """
    Training a BPE Tokenizer on the given corpus.
    :param input_path: str, training corpus path
    :param vocab_size: int, size of the final vocabulary
    :param special_tokens: list[str], list of special tokens
        e.g. ["<|endoftext|>", "<pad>"] which directly added into vocabulary, not participate in merge process
    :param num_processes: int, optional (default=8)
    :return:
        vocab: a dictionary mapping token IDs to token values
            dict[int, bytes] {0: "0", ...}
        merges: list of merged tokens, where each tuple represents two byte-level tokens
            list[tuple[bytes, bytes]]
    """

    if num_processes > os.cpu_count():
        num_processes = os.cpu_count()

    # print("Tokenizing corpus...")
    # 1. Initialize Vocabulary
    vocab = {
        i: bytes([i]) for i in range(256)
    }
    for token in special_tokens:
        """After add each special token into vocab, its length +1"""
        vocab[len(vocab)] = token.encode("utf-8")

    # 2. Pre-tokenization
    pre_tokenization_start_time = time.time()
    """find_chunk_boundaries(file, desired_num_chunks, split_special_token)"""
    with open(input_path, "rb") as f:
        boundaries = find_chunk_boundaries(f, num_processes, "<|endoftext|>".encode("utf-8"))
    """Construct Multi-thread task"""
    """[0 : len(boundaries) - 2], [1 : len(boundaries) - 1]"""
    task_args = [(input_path, start, end, special_tokens) for start, end in zip(boundaries[:-1], boundaries[1:])]
    with Pool(processes=num_processes) as pool:
        chunk_results = pool.map(process_chunk, task_args)
    pre_tokenization_end_time = time.time()
    print(f"Pre-tokenization time: {(pre_tokenization_end_time - pre_tokenization_start_time)/60} min")

    # 3. Compute BPE merges
    merge_start_time = time.time()
    merges: list[tuple[bytes, bytes]] = []
    pre_tokens_bytes: list[list[bytes]] = [token for chunk in chunk_results for token in chunk]
    counts = defaultdict(int)
    pair_to_indices = defaultdict(set) # 有点类似倒排索引表
    for idx, token in enumerate(pre_tokens_bytes):
        for i in range(len(token) - 1): # Token is a list of bytes
            pair = (token[i], token[i + 1])
            counts[pair] += 1
            pair_to_indices[pair].add(idx)

    idx = len(vocab)
    while idx < vocab_size:
        if not counts:
            break

        max_pair: tuple[bytes, bytes] = None
        max_cnt = -1
        for pair, cnt in counts.items():
            if cnt > max_cnt:
                max_pair = pair
                max_cnt = cnt
            elif cnt == max_cnt:
                if max_pair is None or pair > max_pair:
                    max_pair = pair
                    # pair > max_pair select the one which is lexicographically larger

        merges.append(max_pair)
        a, b = max_pair
        new_token = a + b
        vocab[idx] = new_token
        idx += 1

        # process affected indices: find max_pair in which token
        affected_indices = pair_to_indices[max_pair].copy() # ! Note this copy
        for j in affected_indices:
            token = pre_tokens_bytes[j] # find the token which contains the max_pair
            for i in range(len(token) - 1): # change the consists of current token
                old_pair = (token[i], token[i + 1])
                pair_to_indices[old_pair].discard(j)
                # 去除倒排索引表中的docid
                counts[old_pair] -= 1
                # 合并后，token中其他的pair也要变化
                if counts[old_pair] == 0:
                    counts.pop(old_pair)
                    pair_to_indices.pop(old_pair, None)

            merged = [] # 合并后
            i = 0
            while i < len(token):
                if i < len(token) - 1 and token[i] == a and token[i+1] == b: # Location a+b
                    merged.append(new_token)
                    i += 2
                else:
                    merged.append(token[i])
                    i += 1

            pre_tokens_bytes[j] = merged

            token = pre_tokens_bytes[j]
            for i in range(len(token) - 1):
                pair = (token[i], token[i + 1])
                counts[pair] += 1
                pair_to_indices[pair].add(j)
    merge_end_time = time.time()
    print(f"Merging time: {(merge_end_time - merge_start_time)/60} min")
    print(f"All Times: {(pre_tokenization_start_time-pre_tokenization_end_time)/60 + (merge_end_time-merge_start_time)/60}")
    return vocab, merges

