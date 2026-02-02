import regex as re
import os
import json
import heapq
from array import array
from multiprocessing import Pool
from typing import List, Tuple, Dict, Iterator, Iterable
from collections import defaultdict

GPT2_SPLIT_PATTERN = (
    r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
)


# Pre-tokenize with GPT2 pattern !!! FOR Short Text
def pretokenize(text: str) -> list[bytes]:
    str_tokens = re.findall(GPT2_SPLIT_PATTERN, text)
    bytes_tokens = [s.encode("utf-8") for s in str_tokens]
    return bytes_tokens


GPT2_RE = re.compile(GPT2_SPLIT_PATTERN)


# Pre-tokenize with GPT2 pattern !!! FOR Long and Huge Text, Zero RAM Usage
def iter_pretokenize(text: str) -> Iterator[bytes]:
    for m in GPT2_RE.finditer(text):
        yield m.group(0).encode("utf-8")  # yield => Return Iteratively


class PairItem:
    def __init__(self, count, token_id1, token_id2, itos):
        self.count = count
        self.token_id1 = token_id1
        self.token_id2 = token_id2
        self.itos = itos
        self.bytes1 = itos[token_id1]
        self.bytes2 = itos[token_id2]

    def __lt__(self, other): # initialize the heap in python is a minium heap, so provide this function
        # descending order
        if self.count != other.count:
            return self.count > other.count
        # first bytes order
        if self.bytes1 != other.bytes1:
            return self.bytes1 > other.bytes1
        # second bytes order
        return self.bytes2 > other.bytes2

    def __eq__(self, other):
        return (self.count == other.count and
                self.bytes1 == other.bytes1 and
                self.bytes2 == other.bytes2)

    def get_pair(self):
        return (self.token_id1, self.token_id2)


class BPETokenizer:
    def __init__(self, vocab_size: int, special_tokens: list[str] | None = None):
        self.vocab_size = vocab_size
        self.special_tokens = special_tokens if special_tokens else []

        # Pre-process special tokens
        self.special_tokens_bytes = [
            token.encode("utf-8") for token in self.special_tokens
        ]

        # Merged Bytes Pair [(b'', b''), (b'', b''), ...]
        self.merges: List[Tuple[bytes, bytes]] = []

        # stoi: token -> token_id
        self.stoi: Dict[bytes, int] = {}
        # itos: token_id -> token
        self.itos: Dict[int, bytes] = {}
        # merges_rank: [(b'', b''), (b'', b''), ...] -> corresponding rank
        self.merges_rank: Dict[Tuple[bytes, bytes], int] = {}
        self.pair2new: Dict[Tuple[bytes, bytes], int] = {}  # (p1, p2) -> new_token_id

        # initialize vocab
        # 1. Process special tokens first
        for i, token_bytes in enumerate(self.special_tokens_bytes):
            self.stoi[token_bytes] = i
            self.itos[i] = token_bytes
        offset = len(self.special_tokens_bytes)
        # 2. Process normal tokens
        for i in range(256):
            self.stoi[bytes([i])] = i + offset
            self.itos[i + offset] = bytes([i])

        self.vocab = self.itos.copy()


    def _get_stats(self, token_groups: list[list[int]]):
        # Count the frequency of occurrence of all bytes pair
        pair_counts = {}
        for group in token_groups:
            for pair in zip(group, group[1:]):  # this zip would generate all possible bytes pair
                pair_counts[pair] = pair_counts.get(pair, 0) + 1
        return pair_counts

    def _merge_pair_in_groups(self, ids_group: list[list[int]], pair_to_merge: tuple[int, int], new_id: int):
        new_ids_group = []
        for group in ids_group:
            new_group = []
            i = 0
            while i < len(group):
                if i < len(group) - 1 and (group[i], group[i + 1]) == pair_to_merge:  # matched
                    new_group.append(new_id)
                    i += 2
                else:  # not matched
                    new_group.append(group[i])
                    i += 1
            new_ids_group.append(new_group)
        return new_ids_group

    def train(self, path: str | os.PathLike):
        assert self.vocab_size >= len(self.stoi)
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()

        if self.special_tokens:
            special_pattern = f"({'|'.join(re.escape(s) for s in self.special_tokens)})"
            text_parts = re.split(special_pattern, text)
        else:
            text_parts = [text]

        # Pre-tokenizer
        initial_vocab_map = {v: k for k, v in self.itos.items()}
        token_groups = []
        for part in text_parts:
            if part in self.special_tokens or not part:
                continue
            words_in_bytes = pretokenize(part)
            for word in words_in_bytes:
                token_groups.append([initial_vocab_map[bytes([b])] for b in word])

        # BPE Merge Process
        idx = 0  # merged tokens count
        pair_counts = {}  # max heap
        token = {}  # token_id set
        # doubly linked list
        pre = {}  # previous node
        nxt = {}  # next node
        pos = {}  # position set, like an inverted index table

        # Initialize the doubly linked list
        for i, token_lst in enumerate(token_groups):
            if not token_lst or len(token_lst) <= 1:  # no need merge
                continue
            token_lst_len = len(token_lst)
            for j, token_id in enumerate(token_lst):
                idx += 1
                token[idx] = token_id
                nxt[idx] = None if j == token_lst_len -1 else idx + 1 # null when current node is the last one
                pre[idx] = None if j == 0 else idx -1 # null when current node is the first one
                if j == token_lst_len - 1:
                    continue
                # somehow like the _get_stats function
                token_pair = (token_lst[j], token_lst[j + 1])
                pair_counts[token_pair] = pair_counts.get(token_pair, 0) + 1
                if pos.get(token_pair) is None:
                    pos[token_pair] = set()
                pos[token_pair].add(idx)

        # Construct Max Heap
        # travel once
        heap = []
        for (a, b), cnt in pair_counts.items():
            item = PairItem(cnt, a, b, self.itos)
            heapq.heappush(heap, item)

        # update the pair_count
        def update_pair(pair: tuple[int, int], delta: int, pos_idx: int | None=None):
            if pair is None or None in pair:
                return
            pair_counts[pair] = pair_counts.get(pair, 0) + delta
            cnt = pair_counts[pair]
            if cnt <= 0:
                pair_counts.pop(pair, None)
                pos.pop(pair, None)
                return
            if pos_idx is not None:
                ds = pos.setdefault(pair, set())
                if delta > 0:
                    ds.add(pos_idx)
                elif delta < 0:
                    ds.discard(pos_idx)
            a, b = pair
            item = PairItem(cnt, a, b, self.itos)
            heapq.heappush(heap, item)

        # main merge process
        num_merges_needed = self.vocab_size - len(self.stoi)
        while num_merges_needed > 0 and heap:
            if not pair_counts:
                break
            num_merges_needed -= 1

            while heap:
                item = heapq.heappop(heap) # pop the max count one
                p1, p2 = item.get_pair()

                # examine the effectiveness of this pair
                if (p1, p2) not in pair_counts or pair_counts[(p1, p2)] != item.count:
                    continue # already merged

                # this data structure has made sure the one popped is the maximum one

                # merge the new token
                p1_bytes, p2_bytes = self.itos[p1], self.itos[p2]
                self.merges.append((p1_bytes, p2_bytes))
                new_token_bytes = p1_bytes + p2_bytes
                new_token_id = (
                    len(self.stoi)
                    if self.stoi.get(new_token_bytes) is None
                    else self.stoi[new_token_bytes]
                )
                self.stoi[new_token_bytes] = new_token_id
                self.itos[new_token_id] = new_token_bytes

                pos_lst = list(pos.get((p1, p2), set())) # get this pair existing position
                for pos_idx in pos_lst:

                    """
                    n1 <--> n2 <--> n3 <--> n4 <--> n5 <--> n6
                    now, merges n3 and n4 => (n3, n4)
                    1. keep the link between n2 and n3
                    2. keep the link between n4 and n5
                    ---
                    1. delete pair (n2, n3)
                    2. delete pair (n4, n5)
                    3. add pair (n2, (n3,n4) )
                    4. add pair ( (n3,n4), n5)
                    """

                    # get current idx to change the doubly linked list
                    pre_idx = pre[pos_idx]
                    nxt_idx = nxt[pos_idx]
                    nnxt_idx = nxt[nxt_idx] if nxt_idx is not None else None

                    # this pos_idx is the last one in list
                    if nxt_idx is None or token[pos_idx] != p1 or token[nxt_idx] != p2:
                        continue

                    # this pos_idx is not the first one
                    if pre_idx is not None:
                        # keep unchanged
                        nxt[pre_idx] = pos_idx
                        update_pair((token[pre_idx], token[pos_idx]), -1, pre_idx)
                        update_pair((token[pre_idx], new_token_id), 1, pre_idx)

                    if nnxt_idx is not None:
                        pre[nnxt_idx] = pos_idx # delete one
                        update_pair((token[nxt_idx], token[nnxt_idx]), -1, nxt_idx)
                        update_pair((new_token_id, token[nnxt_idx]), 1, pos_idx)

                    pre[pos_idx] = pre_idx
                    nxt[pos_idx] = nnxt_idx
                    token[pos_idx] = new_token_id
                    token[nxt_idx] = None # remove old token, nxt_idx has been merged
                    pre[nxt_idx] = None
                    nxt[nxt_idx] = None

                pair_counts.pop((p1, p2), None)
                pos.pop((p1, p2), None)
                break
        self.merges_rank = {pair:i for i, pair in enumerate(self.merges)}
        self.vocab = self.itos.copy()
        self.pair2new = {(p1, p2): self.stoi[p1+p2] for (p1, p2) in self.merges}

        # Save vocab and merges
        # TODO

    def slow_train(self, path: str | os.PathLike):
        assert self.vocab_size >= len(self.stoi)

        with open(path, "r", encoding="utf-8") as f:
            text = f.read()

        if self.special_tokens:  # Exist special tokens
            special_pattern = f"({'|'.join(re.escape(s) for s in self.special_tokens)})"
            text_parts = re.split(special_pattern, text)
        else:
            text_parts = [text]

        # itos: token_id (k) -> token (v), initial_vocab_map: token (v) -> token_id (k)
        initial_vocab_map = {v: k for k, v in self.itos.items()}
        token_groups = []
        for part in text_parts:
            if part in self.special_tokens or not part:
                continue
            words_in_bytes = pretokenize(part)  # may be a word/sub-word/letter
            for word in words_in_bytes:
                token_groups.append([initial_vocab_map[bytes([b])] for b in word])

        num_merges_needed = self.vocab_size - len(self.stoi)
        for i in range(num_merges_needed):
            # TODO: optimization for more efficient way ✅
            pair_counts = self._get_stats(token_groups)
            if not pair_counts:
                break

            best_pair = max(
                pair_counts,
                key=lambda p: (pair_counts[p], self.itos[p[0]], self.itos[p[1]])  # dictionary order
            )

            # get new token information
            new_token_id = len(self.itos)
            p1_bytes, p2_bytes = self.itos[best_pair[0]], self.itos[best_pair[1]]
            new_token_bytes = p1_bytes + p2_bytes

            self.merges.append((p1_bytes, p2_bytes))

            # update storage
            self.stoi[new_token_bytes] = new_token_id  # bytes -> id
            self.itos[new_token_id] = new_token_bytes  # id -> bytes

            # TODO: optimization for more efficient way ✅
            token_groups = self._merge_pair_in_groups(
                token_groups, best_pair, new_token_id
            )

            self.merges_rank = {pair: i for i, pair in enumerate(self.merges)}
            self.vocab = self.itos.copy()
            self.pair2new = {(p1, p2): self.stoi[p1 + p2] for (p1, p2) in self.merges}

    # Encode text with no special tokens
    def _encode_ordinary_text(self, text_bytes: bytes) -> list[int]:
        if not text_bytes:
            return []

        try:
            text = text_bytes.decode("utf-8")
        except UnicodeDecodeError:
            text = text_bytes.decode("utf-8", errors="replace")

        ids_out = array("H") # H means unsigned short int
        pair_rank = self.merges_rank
        pair2new = self.pair2new
        byte2id = self.stoi # local alias

        # process word chunk by word chunk
        for word_b in iter_pretokenize(text):
            # 1. get word_id
            token_ids = array("H", (byte2id[bytes([b])] for b in word_b))

            # 2. merge: greedy smallest-rank merge until stable
            # smallest-rank means merges_rank with first in
            while True:
                best_rank = 1000000000
                best_pos = -1

                # find the smallest rank pair in this sequence
                for i in range(len(token_ids) - 1):
                    r = pair_rank.get(
                        (self.itos[token_ids[i]], self.itos[token_ids[i + 1]]),
                        1000000000,
                    )
                    if r < best_rank:
                        best_rank, best_pos = r, i
                if best_pos == -1:
                    break

                # replace the best_pos and best_pos + 1 to new token
                new_id = pair2new[
                    (self.itos[token_ids[best_pos]], self.itos[token_ids[best_pos + 1]])
                ]
                token_ids[best_pos : best_pos + 2] = array("H", [new_id])
            ids_out.extend(token_ids)

        # change array to Python list
        return ids_out.tolist()

    def encode(self, text: str) -> list[int]:
        if not text:
            return []

        # match the longer special token first
        sorted_special_tokens = sorted(self.special_tokens, key=len, reverse=True)
        if not sorted_special_tokens:
            return self._encode_ordinary_text(text.encode("utf-8"))

        special_pattern = f"({'|'.join(re.escape(s) for s in sorted_special_tokens)})"
        text_parts = re.split(special_pattern, text)

        all_ids = []
        for part in text_parts:
            if part in self.special_tokens:
                all_ids.append(self.stoi[part.encode("utf-8")])
            elif part:
                all_ids.extend(self._encode_ordinary_text(part.encode("utf-8")))
        return all_ids

    def encode_iterable(self,
                        iterable: Iterable[str],
                        *,
                        output_format: str = "flat") -> Iterator[int] | Iterator[list[int]]:
        flat = output_format == "flat"
        for line in iterable:
            # don't strip \n
            ids = self.encode(line)
            if flat:
                yield from ids # iteratively output
            else:
                yield ids

    def decode(self, ids: list[int]) -> str:
        all_bytes = b"".join(self.itos.get(_id, b"") for _id in ids)
        return all_bytes.decode("utf-8", errors="replace")

    @classmethod
    def from_serialized(cls,
                        vocab: dict[int, bytes],
                        merges: list[tuple[bytes, bytes]],
                        special_tokens: list[str] | None=None):
        instance = cls(vocab_size=len(vocab), special_tokens=special_tokens)
        instance.stoi = {v:k for k, v in vocab.items()}
        instance.itos = vocab
        instance.merges = merges
        instance.merges_rank = {pair: i for i, pair in enumerate(merges)}
        instance.vocab = vocab

        instance.pair2new = {(p1, p2): instance.stoi[p1+p2] for (p1, p2) in merges}

        return instance

"""
RQ1: Sorted max heap -> efficient pair counting
RQ2: Reshape token_id sequence with doubly linked list -> efficient update new token (bytes pair)
    token_id -> unique -> using set !
"""
