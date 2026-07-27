"""Download WildChat-4.8M dataset via HuggingFace streaming with checkpointing."""

import argparse
import json
import logging
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from datasets import load_dataset
from tqdm import tqdm

from src.config import Config

logger = logging.getLogger(__name__)


def download_wildchat(
    output_dir: Path,
    chunk_size: int = 50_000,
    max_rows: int | None = None,
    dataset_name: str = "allenai/WildChat-4.8M",
) -> list[Path]:
    """
    Stream WildChat-4.8M and save as partitioned parquet files.

    Uses HF datasets streaming to avoid loading full 15.3GB into memory.
    Saves in chunks of `chunk_size` rows as individual parquet files.

    Args:
        output_dir: Directory to save parquet chunks.
        chunk_size: Rows per parquet file.
        max_rows: Optional limit for dev/testing.
        dataset_name: HuggingFace dataset identifier.

    Returns:
        List of saved parquet file paths.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = output_dir / "_checkpoint.json"
    completed_chunks = _load_checkpoint(checkpoint_path)
    start_chunk = len(completed_chunks)

    if start_chunk > 0:
        logger.info("Resuming from chunk %d (%d rows already downloaded)", start_chunk, start_chunk * chunk_size)

    logger.info("Streaming dataset: %s", dataset_name)

    rows_buffer = []
    chunk_idx = start_chunk
    rows_seen = start_chunk * chunk_size
    saved_paths = list(completed_chunks)
    total = max_rows or None
    max_retries = 10
    retry_count = 0

    pbar = tqdm(desc="Downloading", total=total, initial=rows_seen, unit="rows")

    def _make_iter(skip_rows: int):
        ds = load_dataset(dataset_name, split="train", streaming=True)
        if skip_rows:
            ds = ds.skip(skip_rows)
        return ds, iter(ds)

    ds, ds_iter = _make_iter(rows_seen)

    try:
        while True:
            try:
                for row in ds_iter:
                    rows_seen += 1
                    rows_buffer.append(row)
                    pbar.update(1)

                    if len(rows_buffer) >= chunk_size:
                        path = _save_chunk(rows_buffer, output_dir, chunk_idx)
                        saved_paths.append(str(path))
                        _save_checkpoint(checkpoint_path, saved_paths)
                        chunk_idx += 1
                        rows_buffer = []
                        retry_count = 0
                        pbar.set_postfix(chunks=chunk_idx)

                    if max_rows and rows_seen >= max_rows:
                        break
                break  # clean exit
            except (RuntimeError, OSError, ConnectionError) as e:
                retry_count += 1
                if retry_count > max_retries:
                    raise
                logger.warning(
                    "Stream connection lost at row %d (%s). Reconnecting (%d/%d)…",
                    rows_seen, e, retry_count, max_retries,
                )
                # Discard partial buffer and resume from last saved checkpoint
                rows_buffer = []
                resume_from = chunk_idx * chunk_size
                rows_seen = resume_from
                pbar.n = resume_from
                pbar.refresh()
                logging.getLogger("huggingface_hub.utils._http").setLevel(logging.ERROR)
                try:
                    del ds_iter, ds
                except Exception:
                    pass
                logging.getLogger("huggingface_hub.utils._http").setLevel(logging.WARNING)
                ds, ds_iter = _make_iter(resume_from)
    finally:
        # Suppress harmless HF HTTP retry warnings during iterator cleanup.
        logging.getLogger("huggingface_hub.utils._http").setLevel(logging.ERROR)
        pbar.close()
        try:
            del ds_iter, ds
        except Exception:
            pass

    # Save final partial chunk
    if rows_buffer:
        path = _save_chunk(rows_buffer, output_dir, chunk_idx)
        saved_paths.append(str(path))
        _save_checkpoint(checkpoint_path, saved_paths)

    logger.info("Download complete: %d rows in %d chunks", rows_seen, len(saved_paths))
    return [Path(p) for p in saved_paths]


def _save_chunk(rows: list[dict], output_dir: Path, chunk_idx: int) -> Path:
    """Save a list of row dicts as a parquet file."""
    path = output_dir / f"wildchat_chunk_{chunk_idx:04d}.parquet"
    table = pa.Table.from_pylist(rows)
    pq.write_table(table, path)
    logger.debug("Saved chunk %d (%d rows) to %s", chunk_idx, len(rows), path)
    return path


def _load_checkpoint(path: Path) -> list[str]:
    """Load list of completed chunk paths from checkpoint file."""
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return []


def _save_checkpoint(path: Path, completed: list[str]) -> None:
    """Save checkpoint with list of completed chunk paths."""
    with open(path, "w") as f:
        json.dump(completed, f)


def main():
    parser = argparse.ArgumentParser(description="Download WildChat dataset")
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--chunk-size", type=int, default=50_000)
    args = parser.parse_args()

    config = Config()
    config.setup_logging()
    config.log_config()

    download_wildchat(
        output_dir=Path(args.output_dir),
        chunk_size=args.chunk_size,
        max_rows=args.max_rows,
        dataset_name=config.dataset_name,
    )


if __name__ == "__main__":
    main()
