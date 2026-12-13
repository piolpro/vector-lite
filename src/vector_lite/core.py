import json
import math


def cosine(a, b):
    if len(a) != len(b):
        raise ValueError("vector dimensions differ")
    dot = sum(float(x) * float(y) for x, y in zip(a, b))
    na = math.sqrt(sum(float(x) * float(x) for x in a))
    nb = math.sqrt(sum(float(y) * float(y) for y in b))
    if not na or not nb:
        return 0.0
    return dot / (na * nb)

class VectorIndex:
    def __init__(self, dimension=None):
        self.dimension = dimension
        self.items = {}

    def add(self, key, vector, metadata=None):
        vector = [float(x) for x in vector]
        if self.dimension is None:
            self.dimension = len(vector)
        if len(vector) != self.dimension:
            raise ValueError("vector dimension {} does not match index dimension {}".format(len(vector), self.dimension))
        self.items[str(key)] = {"vector": vector, "metadata": metadata or {}}

    def delete(self, key):
        return self.items.pop(str(key), None) is not None

    def search(self, query, limit=5):
        results = []
        for key, item in self.items.items():
            score = cosine(query, item["vector"])
            results.append({"key": key, "score": score, "metadata": item["metadata"]})
        results.sort(key=lambda x: (-x["score"], x["key"]))
        return results[:limit]

    def to_dict(self):
        return {"dimension": self.dimension, "items": self.items}

    @classmethod
    def from_dict(cls, data):
        index = cls(data.get("dimension"))
        for key, item in data.get("items", {}).items():
            index.add(key, item["vector"], item.get("metadata", {}))
        return index

    def save(self, path):
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as handle:
            return cls.from_dict(json.load(handle))


def load_embedding_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                rows.append(row)
    return rows
