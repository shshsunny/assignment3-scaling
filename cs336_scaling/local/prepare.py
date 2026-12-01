"""Prepare a bounded, document-disjoint DCLM subset for local runs."""

import argparse
import hashlib
import json
import random
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

DATASET = "mlfoundations/dclm-baseline-1.0-parquet"
TOKENIZER = "NousResearch/Llama-2-7b-hf"


def write_split(path, documents, count):
    """Consume whole documents; discard a split's final document suffix."""
    output = np.lib.format.open_memmap(path, mode="w+", dtype="<u2", shape=(count,))
    offset = 0
    digest = hashlib.sha256()
    try:
        for ids in documents:
            tokens = np.asarray(ids[: count - offset], dtype="<u2")
            output[offset : offset + len(tokens)] = tokens
            digest.update(tokens)
            offset += len(tokens)
            if offset == count:
                output.flush()
                return digest.hexdigest()
    finally:
        del output
    raise ValueError(
        f"Input exhausted after {offset:,} of {count:,} tokens for {path.name}"
    )


def prepare(output, train_tokens, documents, metadata):
    if train_tokens < 1:
        raise ValueError("train_tokens must be positive")
    if output.exists():
        raise FileExistsError(
            f"{output} already exists. Reuse it or choose another directory."
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "dataset"
        stage.mkdir()
        # Validation first keeps the held-out set stable across training budgets.
        for split, count in [("validation", 2**18 + 1), ("train", train_tokens + 1)]:
            checksum = write_split(stage / f"{split}.npy", documents, count)
            metadata[split] = {"tokens": count, "sha256": checksum}
        (stage / "manifest.json").write_text(json.dumps(metadata, indent=2))
        stage.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("local-data/dclm"))
    parser.add_argument("--train-tokens", type=int, default=2**20)
    parser.add_argument(
        "--parquet", type=Path, nargs="+", help="local parquet files, in order"
    )
    parser.add_argument(
        "--tokenizer-json", type=Path, help="local course tokenizer.json"
    )
    args = parser.parse_args()

    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download
    from tokenizers import Tokenizer

    metadata = {"shards": [], "tokenizer": TOKENIZER}
    if args.tokenizer_json:
        tokenizer_path = args.tokenizer_json
    else:
        tokenizer_path = Path(hf_hub_download(TOKENIZER, "tokenizer.json"))
    metadata["tokenizer_sha256"] = hashlib.sha256(
        tokenizer_path.read_bytes()
    ).hexdigest()
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    eos = tokenizer.token_to_id("</s>")
    if (
        eos is None
        or tokenizer.get_vocab_size() != 32000
        or max(tokenizer.get_vocab().values()) >= 32000
    ):
        parser.error("Expected the course Llama-2 32k tokenizer with </s>.")
    tokenizer.no_padding()
    tokenizer.no_truncation()

    def files():
        if args.parquet:
            for path in args.parquet:
                metadata["shards"].append(str(path.resolve()))
                yield path
        else:
            api = HfApi()
            revision = api.dataset_info(DATASET).sha
            metadata.update(dataset=DATASET, revision=revision, shard_seed=67)
            names = api.list_repo_files(DATASET, repo_type="dataset", revision=revision)
            shards = sorted(s for s in names if s.endswith(".parquet"))
            for shard in random.Random(67).sample(shards, len(shards)):
                metadata["shards"].append(shard)
                yield hf_hub_download(
                    DATASET, shard, repo_type="dataset", revision=revision
                )

    def documents():
        for path in files():
            print(f"Tokenizing {path}", flush=True)
            with pq.ParquetFile(path) as source:
                for batch in source.iter_batches(columns=["text"], batch_size=64):
                    for enc in tokenizer.encode_batch(
                        batch.column(0).to_pylist(), add_special_tokens=False
                    ):
                        yield [*enc.ids, eos]

    prepare(args.output, args.train_tokens, documents(), metadata)
    print(f"Dataset ready at {args.output}")


if __name__ == "__main__":
    main()
