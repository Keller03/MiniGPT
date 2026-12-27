from collections import Counter
import pickle

class Tokenizer:

    def __init__(self):

        self.merges = {}
        self.vocab = {i: bytes([i]) for i in range(256)}

    def get_stats(self, tokens: list) -> dict:

        return Counter(zip(tokens, tokens[1:]))

        

    def merge(self, tokens, pair, new_id):

        new_tokens = []
        i = 0

        while i < len(tokens):
            if i < len(tokens) - 1 and (tokens[i], tokens[i + 1]) == pair:
                new_tokens.append(new_id)
                i += 2
            else:
                new_tokens.append(tokens[i])
                i += 1

        return new_tokens

    def train(self, text, vocab_size):

        tokens = list(text.encode("utf-8"))
        num_merges = vocab_size - len(self.vocab)

        for i in range(num_merges):

            stats = self.get_stats(tokens)

            if not stats:
                break

            to_merge = max(stats, key= stats.get)

            new_id = len(self.vocab)

            tokens = self.merge(tokens, to_merge, new_id)

            self.merges[to_merge] = new_id

            self.vocab[new_id] = self.vocab[to_merge[0]] + self.vocab[to_merge[1]]

        return tokens


    def encode(self, text):

        tokens = list(text.encode("utf-8"))

        while len(tokens) >= 2:

            pairs = set(zip(tokens, tokens[1:]))

            pair = min(
                pairs,
                key=lambda p: self.merges.get(p, float("inf"))
            )

            if pair not in self.merges:
                break

            tokens = self.merge(tokens, pair, self.merges[pair])

        return tokens

        
    def decode(self, tokens):

        text = b"".join(self.vocab[i] for i in tokens)
        
        return text.decode("utf-8", errors="replace") 


    def save(self, path):

        state = {
            "merges": self.merges,
            "vocab": self.vocab
        }

        with open(path, "wb") as f:
            pickle.dump(state, f)   

    
    def load(self, path):

        with open(path, "rb") as f:
            state = pickle.load(f)

        self.merges = state["merges"]
        self.vocab = state["vocab"]
 