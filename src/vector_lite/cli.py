import argparse
import json
import sys
from .core import VectorIndex, load_embedding_jsonl


def main(argv=None):
    parser = argparse.ArgumentParser(prog="vector-lite")
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build")
    build.add_argument("embeddings")
    build.add_argument("--index", required=True)
    search = sub.add_parser("search")
    search.add_argument("index")
    search.add_argument("--query", required=True, help="JSON array or file containing one")
    search.add_argument("--limit", type=int, default=5)
    args = parser.parse_args(argv)
    if args.command == "build":
        index = VectorIndex()
        for row in load_embedding_jsonl(args.embeddings):
            key = row.get("key")
            if key is None:
                key = row.get("id")
            if key is None:
                parser.error("each embedding must have a non-null key or id")
            index.add(key, row["embedding"], row.get("metadata", {}))
        index.save(args.index)
        print(json.dumps({"indexed": len(index.items), "dimension": index.dimension}))
    else:
        try:
            query = json.loads(args.query)
        except json.JSONDecodeError:
            query = json.load(open(args.query, encoding="utf-8"))
        print(json.dumps(VectorIndex.load(args.index).search(query, args.limit), indent=2))
    return 0

if __name__ == "__main__":
    sys.exit(main())
