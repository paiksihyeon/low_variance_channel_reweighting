"""Exact bounded-memory five-metric evaluation of float32 pixel scores.

Adapted from the study's exact float32 bucket evaluator. The threshold rule,
score ordering, AP accumulation, and FNR denominator are unchanged.
"""
from __future__ import annotations

import hashlib
import logging
import os
import shutil
from pathlib import Path
from typing import Optional

import numpy as np

TEMP_DIRECTORY_NAME = "_pixel_metric_counts"
LOW_BITS = 16
LOW_SIZE = 1 << LOW_BITS
LOW_MASK = np.uint32(LOW_SIZE - 1)
REDUCTION_GROUPS = 65_536
BUCKET_RAM_BYTES = 2 * LOW_SIZE * np.dtype(np.uint64).itemsize
DEFAULT_RAM_BUDGET_MIB = 512
MAX_SPILL_BUFFER_BYTES = 64 * 1024 * 1024
_STARTUP_LOGGED_PID: Optional[int] = None
COUNT_RECORD = np.dtype([("low", "<u2"), ("positive", "<u8"), ("negative", "<u8")])


def _worker_logger() -> logging.Logger:
    for name in ("repeated_split_worker", "repeat_baseline_worker"):
        logger = logging.getLogger(name)
        if logger.handlers:
            return logger
    return logging.getLogger(__name__)


def _default_max_ram_buckets() -> int:
    value = os.environ.get("PIXEL_METRIC_RAM_BUDGET_MIB", str(DEFAULT_RAM_BUDGET_MIB))
    try:
        budget_mib = int(value)
    except ValueError as exc:
        raise ValueError("PIXEL_METRIC_RAM_BUDGET_MIB must be a positive integer") from exc
    if budget_mib < 1:
        raise ValueError("PIXEL_METRIC_RAM_BUDGET_MIB must be a positive integer")
    budget_bytes = budget_mib * 1024 * 1024
    # Reserve one eighth (at most 64 MiB) for batched append-only deltas.
    spill_reserve = min(budget_bytes // 8, MAX_SPILL_BUFFER_BYTES)
    return max(1, (budget_bytes - spill_reserve) // BUCKET_RAM_BYTES)


def _log_startup_once(max_ram_buckets: int) -> None:
    global _STARTUP_LOGGED_PID
    pid = os.getpid()
    if _STARTUP_LOGGED_PID == pid:
        return
    source_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    _worker_logger().info(
        "[pixel-metric] implementation=bounded_ram_v2 ram_budget=%d "
        "spill_mode=append_only source_sha256=%s",
        max_ram_buckets * BUCKET_RAM_BYTES + min(
            MAX_SPILL_BUFFER_BYTES,
            max(BUCKET_RAM_BYTES, max_ram_buckets * BUCKET_RAM_BYTES // 8),
        ), source_sha256,
    )
    _STARTUP_LOGGED_PID = pid


def log_pixel_metric_startup() -> None:
    """Log the metric policy before native fit, once worker logging is configured."""
    _log_startup_once(_default_max_ram_buckets())


def _sortable_float32_key(scores: np.ndarray) -> np.ndarray:
    """Map finite float32 values to uint32 keys ordered by numeric value."""
    values = np.ascontiguousarray(scores, dtype=np.float32)
    bits = values.view(np.uint32).copy()
    # NumPy/sklearn treat both signed zeros as one threshold.
    bits[values == 0] = 0
    negative = (bits & np.uint32(0x80000000)) != 0
    return np.where(negative, ~bits, bits ^ np.uint32(0x80000000)).astype(
        np.uint32
    )


def _float32_from_sortable_key(keys: np.ndarray) -> np.ndarray:
    """Invert ``_sortable_float32_key`` for threshold reporting."""
    keys = np.ascontiguousarray(keys, dtype=np.uint32)
    negative = (keys & np.uint32(0x80000000)) == 0
    bits = np.where(negative, ~keys, keys ^ np.uint32(0x80000000)).astype(
        np.uint32
    )
    return bits.view(np.float32)


def _safe_remove_count_directory(run_dir: Path) -> None:
    run_dir = run_dir.resolve()
    target = run_dir / TEMP_DIRECTORY_NAME
    try:
        target.lstat()
    except FileNotFoundError:
        return
    if target.is_symlink() or not target.is_dir() or target.resolve().parent != run_dir:
        raise RuntimeError(f"refusing unsafe pixel metric count path: {target}")
    shutil.rmtree(target)


class ExactPixelMetricAccumulator:
    """Aggregate exact float32-score class counts with bounded working memory."""

    def __init__(
        self,
        run_dir: Path,
        evaluation_batch_size: int,
        *,
        chunk_pixels: Optional[int] = None,
        max_ram_buckets: Optional[int] = None,
    ):
        self.run_dir = Path(run_dir).resolve()
        self.run_dir.mkdir(parents=True, exist_ok=True)
        if evaluation_batch_size < 1:
            raise ValueError("evaluation_batch_size must be positive")
        self.chunk_pixels = int(
            chunk_pixels or max(65_536, evaluation_batch_size * 65_536)
        )
        if self.chunk_pixels < 1:
            raise ValueError("chunk_pixels must be positive")
        if max_ram_buckets is None:
            max_ram_buckets = _default_max_ram_buckets()
        if max_ram_buckets < 1:
            raise ValueError("max_ram_buckets must be positive")
        self.max_ram_buckets = int(max_ram_buckets)
        _log_startup_once(self.max_ram_buckets)
        _safe_remove_count_directory(self.run_dir)
        self.count_dir = self.run_dir / TEMP_DIRECTORY_NAME
        self.count_dir.mkdir(exist_ok=False)
        self.count = self.positive_count = self.negative_count = 0
        self._bucket_ids: set[int] = set()
        self._ram_buckets: dict[int, np.ndarray] = {}
        self._spill_buffer_limit = min(
            MAX_SPILL_BUFFER_BYTES,
            max(BUCKET_RAM_BYTES, self.max_ram_buckets * BUCKET_RAM_BYTES // 8),
        )
        self._pending_records: dict[int, list[np.ndarray]] = {}
        self._pending_bytes = 0
        self._spilled = False
        self._peak_ram_bytes = 0
        self._disk_flush_count = 0
        self._images_processed = 0
        self._score_buffer: Optional[np.ndarray] = None
        self._label_buffer: Optional[np.ndarray] = None
        self._buffered_pixels = 0
        self._buffer_failed = False
        self._finalized = False
        self._first_zero_bits: Optional[np.uint32] = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.cleanup()

    def _bucket_path(self, bucket: int) -> Path:
        if not 0 <= bucket < LOW_SIZE:
            raise ValueError(f"invalid float32 count bucket: {bucket}")
        return self.count_dir / f"bucket_{bucket:04x}.counts"

    def _append_records(self, bucket: int, low: np.ndarray,
                        positive: np.ndarray, negative: np.ndarray) -> None:
        records = np.empty(len(low), dtype=COUNT_RECORD)
        records["low"] = low
        records["positive"] = positive
        records["negative"] = negative
        self._pending_records.setdefault(bucket, []).append(records)
        self._pending_bytes += records.nbytes
        self._peak_ram_bytes = max(
            self._peak_ram_bytes,
            len(self._ram_buckets) * BUCKET_RAM_BYTES + self._pending_bytes,
        )
        if self._pending_bytes >= self._spill_buffer_limit:
            self._flush_pending_records()

    def _flush_pending_records(self) -> None:
        for bucket in sorted(self._pending_records):
            pieces = self._pending_records[bucket]
            with self._bucket_path(bucket).open("ab") as stream:
                for records in pieces:
                    records.tofile(stream)
            self._disk_flush_count += 1
        self._pending_records.clear()
        self._pending_bytes = 0

    def _spill_ram_buckets(self) -> None:
        # Only reached when the explicit RAM bound is exceeded. Append sparse
        # deltas thereafter; no existing bucket is rewritten in the hot loop.
        for bucket, counts in self._ram_buckets.items():
            occupied = np.flatnonzero((counts[0] != 0) | (counts[1] != 0))
            self._append_records(bucket, occupied, counts[0, occupied],
                                 counts[1, occupied])
        self._ram_buckets.clear()
        self._spilled = True

    def _merge_bucket(
        self,
        bucket: int,
        new_low: np.ndarray,
        new_positive: np.ndarray,
        new_negative: np.ndarray,
    ) -> None:
        self._bucket_ids.add(bucket)
        if self._spilled:
            self._append_records(bucket, new_low, new_positive, new_negative)
            return
        counts = self._ram_buckets.get(bucket)
        if counts is None:
            if len(self._ram_buckets) == self.max_ram_buckets:
                self._spill_ram_buckets()
                self._append_records(bucket, new_low, new_positive, new_negative)
                return
            counts = np.zeros((2, LOW_SIZE), dtype=np.uint64)
            self._ram_buckets[bucket] = counts
            self._peak_ram_bytes = max(self._peak_ram_bytes,
                                       len(self._ram_buckets) * counts.nbytes)
        old_positive = counts[0, new_low].copy()
        old_negative = counts[1, new_low].copy()
        updated_positive = old_positive + new_positive
        updated_negative = old_negative + new_negative
        if np.any(updated_positive < old_positive) or np.any(
            updated_negative < old_negative
        ):
            raise OverflowError("pixel metric uint64 count overflow")
        counts[0, new_low] = updated_positive
        counts[1, new_low] = updated_negative

    def _append_chunk(self, scores: np.ndarray, labels: np.ndarray) -> None:
        keys = _sortable_float32_key(scores)
        order = np.argsort(keys, kind="stable")
        ordered_keys = keys[order]
        ordered_labels = labels[order].astype(np.uint64, copy=False)
        starts = np.r_[
            0,
            np.flatnonzero(ordered_keys[1:] != ordered_keys[:-1]) + 1,
        ]
        ends = np.r_[starts[1:], len(ordered_keys)]
        unique_keys = ordered_keys[starts]
        positive = np.add.reduceat(ordered_labels, starts)
        total = (ends - starts).astype(np.uint64)
        negative = total - positive

        high = (unique_keys >> np.uint32(LOW_BITS)).astype(np.uint16)
        bucket_starts = np.r_[0, np.flatnonzero(high[1:] != high[:-1]) + 1]
        bucket_ends = np.r_[bucket_starts[1:], len(high)]
        for start, end in zip(bucket_starts, bucket_ends):
            bucket = int(high[start])
            low = (unique_keys[start:end] & LOW_MASK).astype(np.uint16)
            self._merge_bucket(
                bucket,
                low,
                positive[start:end],
                negative[start:end],
            )

    def _ensure_buffer(self) -> None:
        if self._score_buffer is None and self._label_buffer is None:
            score_buffer = np.empty(self.chunk_pixels, dtype=np.float32)
            label_buffer = np.empty(self.chunk_pixels, dtype=np.uint8)
            self._score_buffer = score_buffer
            self._label_buffer = label_buffer
        elif self._score_buffer is None or self._label_buffer is None:
            raise AssertionError("pixel metric buffer is only partially initialized")

    def _flush_buffer(self) -> None:
        if self._buffered_pixels == 0:
            return
        if self._score_buffer is None or self._label_buffer is None:
            raise AssertionError("pixel metric buffer is not initialized")

        try:
            self._append_chunk(
                self._score_buffer[: self._buffered_pixels],
                self._label_buffer[: self._buffered_pixels],
            )
        except BaseException:
            self._buffer_failed = True
            raise
        self._buffered_pixels = 0

    def append(self, score, truth) -> None:
        if self._buffer_failed:
            raise RuntimeError("pixel metric buffer is unusable after a failed flush")
        scores = np.asarray(score, dtype=np.float32).reshape(-1)
        labels = np.asarray(truth, dtype=np.uint8).reshape(-1)
        if not scores.size or scores.size != labels.size:
            raise ValueError("pixel scores/GT must be non-empty and equal length")
        if not np.isfinite(scores).all() or not np.all((labels == 0) | (labels == 1)):
            raise ValueError("pixel scores must be finite and GT must be binary")

        # sklearn's stable threshold sort keeps one sign for a tied zero
        # threshold: the first zero in original image/pixel input order.
        if self._first_zero_bits is None:
            zero_positions = np.flatnonzero(scores == 0)
            if zero_positions.size:
                self._first_zero_bits = scores.view(np.uint32)[zero_positions[0]]

        positives = int(np.count_nonzero(labels))
        self._ensure_buffer()
        if self._score_buffer is None or self._label_buffer is None:
            raise AssertionError("pixel metric buffer is not initialized")

        try:
            offset = 0
            while offset < scores.size:
                available = self.chunk_pixels - self._buffered_pixels
                take = min(available, scores.size - offset)
                input_stop = offset + take
                buffer_stop = self._buffered_pixels + take
                self._score_buffer[self._buffered_pixels : buffer_stop] = scores[
                    offset:input_stop
                ]
                self._label_buffer[self._buffered_pixels : buffer_stop] = labels[
                    offset:input_stop
                ]
                self._buffered_pixels = buffer_stop
                offset = input_stop

                if self._buffered_pixels == self.chunk_pixels:
                    self._flush_buffer()
        except BaseException:
            self._buffer_failed = True
            raise

        self.count += int(labels.size)
        self.positive_count += positives
        self.negative_count += int(labels.size) - positives
        self._images_processed += 1

    def _read_spilled_bucket(self, bucket: int) -> np.ndarray:
        counts = np.zeros((2, LOW_SIZE), dtype=np.uint64)
        path = self._bucket_path(bucket)
        with path.open("rb") as stream:
            while True:
                records = np.fromfile(stream, dtype=COUNT_RECORD, count=REDUCTION_GROUPS)
                if not len(records):
                    break
                # Each key's count is bounded by the total pixel count, so
                # uint64 addition cannot overflow in ordinary runs.
                if self.count <= np.iinfo(np.uint64).max:
                    np.add.at(counts[0], records["low"], records["positive"])
                    np.add.at(counts[1], records["low"], records["negative"])
                else:
                    for record in records:
                        low = record["low"]
                        old_positive = counts[0, low]
                        old_negative = counts[1, low]
                        positive = old_positive + record["positive"]
                        negative = old_negative + record["negative"]
                        if positive < old_positive or negative < old_negative:
                            raise OverflowError("pixel metric uint64 count overflow")
                        counts[0, low] = positive
                        counts[1, low] = negative
        return counts

    def _iter_group_blocks(self):
        for bucket in sorted(self._bucket_ids, reverse=True):
            counts = (self._read_spilled_bucket(bucket) if self._spilled
                      else self._ram_buckets[bucket])
            occupied = np.flatnonzero((counts[0] != 0) | (counts[1] != 0))
            low = occupied.astype(np.uint16)
            positive = np.asarray(counts[0, occupied]).copy()
            negative = np.asarray(counts[1, occupied]).copy()
            descending = slice(None, None, -1)
            keys = (
                np.uint32(bucket) << np.uint32(LOW_BITS)
            ) | low[descending].astype(np.uint32)
            yield (
                _float32_from_sortable_key(keys),
                positive[descending],
                negative[descending],
            )

    def _iter_metric_blocks(self):
        """Yield fixed-size descending groups independent of ingest chunking."""
        pending_scores: list[np.ndarray] = []
        pending_positive: list[np.ndarray] = []
        pending_negative: list[np.ndarray] = []
        pending_count = 0
        for scores, positives, negatives in self._iter_group_blocks():
            offset = 0
            while offset < len(scores):
                take = min(REDUCTION_GROUPS - pending_count, len(scores) - offset)
                pending_scores.append(scores[offset:offset + take])
                pending_positive.append(positives[offset:offset + take])
                pending_negative.append(negatives[offset:offset + take])
                pending_count += take
                offset += take
                if pending_count == REDUCTION_GROUPS:
                    yield (
                        np.concatenate(pending_scores),
                        np.concatenate(pending_positive),
                        np.concatenate(pending_negative),
                    )
                    pending_scores.clear()
                    pending_positive.clear()
                    pending_negative.clear()
                    pending_count = 0
        if pending_count:
            yield (
                np.concatenate(pending_scores),
                np.concatenate(pending_positive),
                np.concatenate(pending_negative),
            )

    @staticmethod
    def _f1(tp, fp, positive_count: int):
        precision = np.divide(
            tp,
            tp + fp,
            out=np.zeros_like(tp, dtype=np.float64),
            where=(tp + fp) != 0,
        )
        recall = tp / positive_count
        return np.divide(
            2 * precision * recall,
            precision + recall,
            out=np.zeros_like(precision),
            where=(precision + recall) != 0,
        )

    def finalize(self) -> tuple[dict[str, object], dict[str, object]]:
        if self._finalized:
            raise RuntimeError("pixel metrics already finalized")
        if self._buffer_failed:
            raise RuntimeError("pixel metric buffer is unusable after a failed flush")

        self._flush_buffer()
        self._flush_pending_records()
        self._score_buffer = None
        self._label_buffer = None

        if not self.count or not self.positive_count or not self.negative_count:
            raise ValueError("pixel evaluation requires both positive and negative classes")

        tp_total = fp_total = candidate_count = 0
        maximum = 0.0
        ap = 0.0
        ap_compensation = 0.0

        # First descending-threshold pass: maximum F1 and AP.
        for _, positives, negatives in self._iter_metric_blocks():
            tp = tp_total + np.cumsum(positives, dtype=np.uint64)
            fp = fp_total + np.cumsum(negatives, dtype=np.uint64)
            precision = tp / (tp + fp)
            f1 = self._f1(tp, fp, self.positive_count)
            maximum = max(maximum, float(f1.max()))
            ap_block = float(
                np.sum(
                    precision * (positives / self.positive_count),
                    dtype=np.float64,
                )
            )
            value = ap_block - ap_compensation
            updated = ap + value
            ap_compensation = (updated - ap) - value
            ap = updated
            tp_total, fp_total = int(tp[-1]), int(fp[-1])
            candidate_count += len(tp)

        # Preserve np.isclose(..., rtol=0, atol=1e-15) globally and choose
        # the last descending match, which is the lowest tied threshold.
        tp_total = fp_total = descending_offset = tied_count = 0
        selected = None
        for scores, positives, negatives in self._iter_metric_blocks():
            tp = tp_total + np.cumsum(positives, dtype=np.uint64)
            fp = fp_total + np.cumsum(negatives, dtype=np.uint64)
            f1 = self._f1(tp, fp, self.positive_count)
            tied = np.flatnonzero(np.isclose(f1, maximum, rtol=0, atol=1e-15))
            tied_count += len(tied)
            if tied.size:
                index = int(tied[-1])
                selected = (
                    float(scores[index]),
                    int(tp[index]),
                    int(fp[index]),
                    descending_offset + index,
                )
            tp_total, fp_total = int(tp[-1]), int(fp[-1])
            descending_offset += len(tp)
        if selected is None:
            raise AssertionError("no F1-max threshold selected")

        threshold, tp, fp, selected_descending = selected
        if threshold == 0.0 and self._first_zero_bits is not None:
            threshold = float(np.asarray([self._first_zero_bits], dtype=np.uint32).view(np.float32)[0])
        fn = self.positive_count - tp
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / self.positive_count
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        values = {
            "pixel_ap": float(ap),
            "pixel_f1": float(f1),
            "pixel_precision": float(precision),
            "pixel_recall": float(recall),
            "pixel_fn_rate": float(fn / self.positive_count),
        }
        diagnostics = {
            "threshold": threshold,
            "candidate_count": candidate_count,
            "tied_maximum_count": tied_count,
            "selected_index": candidate_count - 1 - selected_descending,
            "tie_breaking": "lowest_threshold_among_exact_f1_ties",
            "prediction_operator": ">=",
            "storage": "float32_bit_bucket_unique_class_counts",
            "aggregation": "exact_float32_score_positive_negative_counts",
            "ingest_chunk_pixels": self.chunk_pixels,
            "score_bucket_bits": LOW_BITS,
            "score_bucket_count": len(self._bucket_ids),
            "unique_score_count": candidate_count,
            "pixel_count": self.count,
        }
        ram_bytes = self._peak_ram_bytes + self.chunk_pixels * (
            np.dtype(np.float32).itemsize + np.dtype(np.uint8).itemsize
        )
        _worker_logger().info(
            "PIXEL_METRIC_AGGREGATION_MODE=ram_bounded_vectorized "
            "PIXEL_METRIC_BUCKET_COUNT=%d PIXEL_METRIC_RAM_BYTES=%d "
            "PIXEL_METRIC_DISK_FLUSH_COUNT=%d PIXEL_METRIC_IMAGES_PROCESSED=%d",
            len(self._bucket_ids), ram_bytes, self._disk_flush_count,
            self._images_processed,
        )
        self._finalized = True
        return values, diagnostics

    def cleanup(self) -> None:
        self._score_buffer = None
        self._label_buffer = None
        self._buffered_pixels = 0
        self._ram_buckets.clear()
        self._pending_records.clear()
        self._pending_bytes = 0
        _safe_remove_count_directory(self.run_dir)


def evaluate_exact_pixel_arrays(
    y_true,
    y_score,
    run_dir: Path,
    *,
    chunk_pixels: int,
):
    """Small-array convenience wrapper; production appends one sample at a time."""
    with ExactPixelMetricAccumulator(
        run_dir, 1, chunk_pixels=chunk_pixels
    ) as accumulator:
        accumulator.append(y_score, y_true)
        return accumulator.finalize()
