"""Train one configuration on one visible GPU and save its validation curve."""

import argparse
import json
import math
import os
import re
import tempfile
import time
from pathlib import Path

import numpy as np

from cs336_scaling.schemas import TrainingConfig

EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "a800.json"


def token_window(stream, start, count, seq_len, batch_size, vocab_size):
    window = stream[start : start + count + 1]
    if len(window) != count + 1:
        raise ValueError(f"Missing tokens for window [{start}, {start + count + 1})")
    if window.min() < 0 or window.max() >= vocab_size:
        raise ValueError(
            f"Token ID outside [0, {vocab_size}). Check tokenizer and config."
        )
    ids = np.asarray(window, dtype=np.int32)
    shape = (-1, batch_size, seq_len)
    return ids[:-1].reshape(shape), ids[1:].reshape(shape)


def load_stream(directory, split, count):
    path = directory / f"{split}.npy"
    stream = np.load(path, mmap_mode="r", allow_pickle=False)
    if stream.ndim != 1 or stream.dtype.kind not in "iu" or len(stream) < count + 1:
        raise ValueError(
            f"{path} must be a 1D integer array with at least {count + 1:,} tokens"
        )
    return stream


def run(config, train, validation, out, metadata):
    import equinox.nn as nn
    import jax
    from jax.sharding import AxisType, NamedSharding, PartitionSpec as P

    from cs336_scaling.training.data import Batch
    from cs336_scaling.training.loop import outer_loss
    from cs336_scaling.training.model.basic_model import BasicCausalLM
    from cs336_scaling.training.model.jax_utils import count_params

    devices = jax.devices()
    if len(devices) != 1 or devices[0].platform != "gpu":
        raise RuntimeError(
            f"Expected one CUDA GPU, found {devices}. Set CUDA_VISIBLE_DEVICES to one GPU."
        )
    mesh = jax.make_mesh((1,), ("fsdp",), axis_types=(AxisType.Explicit,))
    jax.set_mesh(mesh)
    sharding = NamedSharding(mesh, P(None, "fsdp", None))

    def batch(stream, start, count, batch_size):
        x, y = token_window(
            stream,
            start,
            count,
            config.seq_len,
            batch_size,
            config.architecture_config.vocab_size,
        )
        return jax.device_put(Batch(input_ids=x, labels=y), sharding)

    @jax.jit
    def initialize():
        model, state = nn.make_with_state(BasicCausalLM)(
            config.architecture_config, key=jax.random.PRNGKey(config.model_seed)
        )
        return model.apply_sharding(mesh), state

    model, state = initialize()
    opt_state = config.optimizer_config.build(config).init(model)
    step_tokens = config.eval_every_tokens
    val_batch = batch(validation, 0, config.n_val_tokens, config.val_batch_size)
    train_batch = batch(train, 0, step_tokens, config.train_batch_size)
    jax.block_until_ready((model, opt_state, val_batch, train_batch))
    print(f"Compiling on {devices[0].device_kind}", flush=True)
    compile_start = time.perf_counter()
    step = outer_loss.lower(
        model, state, train_batch, val_batch, config, opt_state
    ).compile()
    metadata.update(
        model_params=count_params(model),
        compile_seconds=time.perf_counter() - compile_start,
        device=devices[0].device_kind,
        gpu_count=1,
        jax_version=jax.__version__,
        attention_backend="xla",
        cuda_visible_devices=os.getenv("CUDA_VISIBLE_DEVICES"),
        config_id=config.unique_id,
    )
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2))
    losses = []
    started = time.perf_counter()
    with (out / "metrics.jsonl").open("x", buffering=1) as log:
        for i in range(config.n_evals):
            if i:
                train_batch = batch(
                    train, i * step_tokens, step_tokens, config.train_batch_size
                )
            # Same initial rotary-cache structure at each call to the compiled function.
            result = step(model, state, train_batch, val_batch, opt_state)
            jax.block_until_ready(result)
            model, opt_state = result.model, result.opt_state
            train_loss = float(np.asarray(result.train_losses, dtype=np.float32).mean())
            val_loss = float(result.val_loss)
            if not math.isfinite(train_loss) or not math.isfinite(val_loss):
                raise FloatingPointError(f"Non-finite loss at evaluation {i + 1}")
            elapsed = time.perf_counter() - started
            tokens = (i + 1) * step_tokens
            row = dict(
                tokens=tokens,
                optimizer_steps=(i + 1) * config.optimizer_steps_per_eval,
                train_loss=train_loss,
                val_loss=val_loss,
                training_seconds=elapsed,
            )
            log.write(json.dumps(row) + "\n")
            print(row, flush=True)
            losses.append(val_loss)
            if elapsed > config.max_runtime_seconds:
                raise TimeoutError(f"Training exceeded {config.max_runtime_seconds}s")
    summary = dict(
        metadata,
        status="completed",
        train_tokens=tokens,
        val_losses=losses,
        final_val_loss=losses[-1],
        training_seconds=elapsed,
        tokens_per_second=tokens / elapsed,
        gpu_hours=elapsed / 3600,
    )
    pending = out / "result.tmp"
    pending.write_text(json.dumps(summary, indent=2))
    pending.replace(out / "result.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument(
        "--smoke", action="store_true", help="tiny offline run with synthetic tokens"
    )
    inputs.add_argument(
        "--data", type=Path, help="directory containing train.npy and validation.npy"
    )
    parser.add_argument(
        "--config",
        type=Path,
        help="course TrainingConfig JSON; defaults to examples/a800.json",
    )
    parser.add_argument("--output-root", type=Path, default=Path("local-runs"))
    args = parser.parse_args()
    if args.config and args.smoke:
        parser.error("--smoke uses a built-in configuration")
    raw = json.loads((args.config or EXAMPLE).read_text())
    if args.smoke:
        raw["architecture_config"].update(
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=1,
            num_attention_heads=1,
            num_key_value_heads=1,
            vocab_size=256,
        )
        raw.update(train_batch_size=2, total_train_tokens=4096, n_evals=2)
    config = TrainingConfig.model_validate(raw)
    if args.smoke:
        rng = np.random.default_rng(42)
        train = rng.integers(256, size=config.total_train_tokens + 1, dtype=np.uint16)
        validation = rng.integers(256, size=config.n_val_tokens + 1, dtype=np.uint16)
        metadata = {"data_kind": "synthetic-smoke"}
    else:
        train = load_stream(args.data, "train", config.total_train_tokens)
        validation = load_stream(args.data, "validation", config.n_val_tokens)
        metadata = {"data_kind": "corpus", "data_path": str(args.data.resolve())}
        manifest = args.data / "manifest.json"
        if manifest.exists():
            metadata["dataset_manifest"] = json.loads(manifest.read_text())
    args.output_root.mkdir(parents=True, exist_ok=True)
    device = os.getenv("CUDA_VISIBLE_DEVICES") or "auto"
    config_name = "smoke" if args.smoke else (args.config or EXAMPLE).stem
    # CUDA also accepts GPU UUIDs and MIG identifiers containing slashes.
    tag = re.sub(r"[^\w.-]+", "-", f"gpu{device}-{config_name}")
    tag = tag.encode("utf-8")[:160].decode("utf-8", errors="ignore")
    out = Path(
        tempfile.mkdtemp(prefix=f"{tag}-{config.unique_id}-", dir=args.output_root)
    )
    print(f"Run directory: {out}", flush=True)
    (out / "training_config.json").write_text(config.model_dump_json(indent=2))
    os.environ["CS336_ATTENTION_BACKEND"] = "xla"
    os.environ.setdefault("JAX_PLATFORMS", "cuda")
    try:
        run(config, train, validation, out, metadata)
    except (Exception, KeyboardInterrupt) as exc:
        (out / "failure.json").write_text(
            json.dumps({"type": type(exc).__name__, "message": str(exc)})
        )
        raise


if __name__ == "__main__":
    main()
