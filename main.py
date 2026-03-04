from tests.adapters import *
import numpy as np
import math
from collections import Counter, defaultdict
import jaxtyping
from dataclasses import dataclass

class CharacterTokenizer():
    def encode(self, string: str) -> list[int]:
        return list(map(ord, string))

    def decode(self, indices: list[int]) -> str:
        return "".join(map(chr, indices))

class ByteTokenizer():
    def encode(self, string: str) -> list[int]:
        string_bytes = string.encode("utf-8")
        indices = list(map(int, string_bytes))

    def decode(self, indices: list[int]) -> str:
        string_bytes = bytes(indices)
        string = string_bytes.decode("utf-8")

@dataclass(frozen = True)
class BPETokenizerParams:
    vocab: dict[int, bytes]
    merges: dict[tuple[int, int], int]

def merge(indices: list[int], pair: tuple[int, int], new_index: int) -> list[int]:
    new_indices = []
    i = 0
    while i < len(indices):
        if i + 1 < len(indices) and indices[i] == pair[0] and indices[i + 1] == pair[1]:
            new_indices.append(new_index)
            i += 2
        else:
            new_indices.append(indices[i])
            i += 1
    return new_indices

class BPETokizer():
    def __init__(self, params: BPETokenizerParams):
        self.param = params
        
    def encode(self, string: str) -> list[int]:
        indices = list(map(int, string.encode("utf-8")))
        for pair, new_index in self.param.merges:
            indices = merge(indices, pair, new_index)
        return indices

    def decode(self, indices: list[int]) -> str:
        bytes_list = list(map(self.param.vocab.get, indices))
        string = b"".join(bytes_list).decode("utf-8")
        return string

def get_compression_ratio(string: str, indices: list[int]) -> float:
    """Given `string` that has been tokenized into `indices`, ."""
    num_bytes = len(bytes(string, encoding="utf-8"))  # @inspect num_bytes
    num_tokens = len(indices)                       # @inspect num_tokens
    return num_bytes / num_tokens

def train_bpe(string: str, num_merges: int) -> BPETokenizerParams:
    indices = list(map(int, string.encode("utf-8")))
    merges: dict[tuple[int, int], int] = {}
    vocab: dict[int, bytes] = {x: bytes([x]) for x in range(256)}

    for i in range(num_merges):
        counts = defaultdict(int)
        
        for index1, index2 in zip(indices, indices[1:]):
            counts[(index1, index2)] += 1

        pair = max(counts, key = counts.get)
        new_index = 256 + i
        merges[pair] = new_index
        vocab[new_index] = vocab[index1] + vocab[index2]
        indices = merge(indices, pair, new_index)

    return BPETokenizerParams(vocab = vocab, merges = merges)


ct = CharacterTokenizer()

import tiktoken
gpt2_tok = tiktoken.get_encoding("gpt2")

assert ord("a") == 97
assert ord("🌍") == 127757

assert chr(97) == "a"
assert chr(127757) == "🌍"

tokenizer = CharacterTokenizer()

string = "Hello, 🌍! 你好!"
indices = tokenizer.encode(string)
reconstructed_string = tokenizer.decode(indices)
assert string == reconstructed_string
vocabulary_size = max(indices) + 1
compression_ratio = get_compression_ratio(string, indices)

string = "the cat in the hat"
params = train_bpe(string, 3)
tokenizer = BPETokenizerParams(params)

string = "the quick brown fox"
indices = tokenizer.encode(string)
print(indices)
recons = tokenizer.decode(indices)
print(recons)

import pdb
pdb.set_trace()