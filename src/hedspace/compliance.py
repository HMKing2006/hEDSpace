"""All of Us Data & Statistics Dissemination Policy compliance checks."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from hedspace.constants import AOU_MIN_CELL_SIZE, PROHIBITED_ID_COLUMNS


class AoUComplianceError(ValueError):
    """Raised when an exportable summary violates AoU participant or <20 cell rules."""


def _iter_rows_and_columns(data: Any) -> tuple[list[str], list[Mapping[str, Any]]]:
    """Normalize a pandas DataFrame or sequence of dict rows into (columns, rows)."""
    if hasattr(data, "columns") and hasattr(data, "to_dict"):
        cols = [str(c) for c in data.columns]
        rows = data.to_dict(orient="records")
        return cols, rows
    if isinstance(data, Sequence) and not isinstance(data, (str, bytes)):
        rows = list(data)
        cols_set: list[str] = []
        seen: set[str] = set()
        for row in rows:
            if not isinstance(row, Mapping):
                raise TypeError("Expected mapping rows or a DataFrame.")
            for k in row.keys():
                ks = str(k)
                if ks not in seen:
                    seen.add(ks)
                    cols_set.append(ks)
        return cols_set, rows
    raise TypeError(f"Unsupported table type for compliance check: {type(data)!r}")


def check_dataframe_aou_compliance(
    data: Any,
    count_cols: Iterable[str] | None = None,
    total_pairs: Sequence[tuple[str, Sequence[str]]] | None = None,
    min_cell_size: int = AOU_MIN_CELL_SIZE,
) -> None:
    """Validate that a table has no participant ID columns, <20 cells, or <20 residuals.

    Args:
        data: pandas DataFrame or sequence of dict records.
        count_cols: Explicit columns holding participant/entity counts to check for 0 < c < min_cell_size.
            If None, checks all columns whose names begin with ``n_`` or end with ``_count`` / ``_n``.
        total_pairs: Optional sequence of ``(total_col, part_cols)`` tuples; rejects any row where
            ``0 < total - sum(parts) < min_cell_size`` (prevents back-calculation by subtraction).
        min_cell_size: Minimum allowed nonzero count (default: 20).

    Raises:
        AoUComplianceError: If any dissemination rule is violated.
    """
    cols, rows = _iter_rows_and_columns(data)
    lower_cols = {c.lower(): c for c in cols}
    bad_ids = [lower_cols[c] for c in PROHIBITED_ID_COLUMNS if c in lower_cols]
    if bad_ids:
        raise AoUComplianceError(
            f"Prohibited participant identifier column(s) found in exportable table: {bad_ids}"
        )

    if count_cols is None:
        inferred = [
            c
            for c in cols
            if c.lower() in {"n", "count", "total", "n_total", "n_cases", "n_controls"}
            or c.lower().startswith("n_")
            or c.lower().endswith(("_count", "_n"))
        ]
    else:
        inferred = list(count_cols)

    for row_idx, row in enumerate(rows):
        for col in inferred:
            if col not in row or row[col] is None:
                continue
            val = row[col]
            if isinstance(val, bool):
                continue
            try:
                num = float(val)
            except (TypeError, ValueError):
                continue
            if num != num:  # NaN
                continue
            if 0 < num < min_cell_size:
                raise AoUComplianceError(
                    f"AoU small-cell violation at row {row_idx}, column '{col}': count {val} < {min_cell_size}."
                )

        if total_pairs:
            for total_col, part_cols in total_pairs:
                if total_col not in row or row[total_col] is None:
                    continue
                total_val = float(row[total_col])
                parts_sum = 0.0
                for pcol in part_cols:
                    pval = row.get(pcol)
                    if pval is not None:
                        parts_sum += float(pval)
                residual = total_val - parts_sum
                if 0 < residual < min_cell_size:
                    raise AoUComplianceError(
                        f"AoU back-calculation violation at row {row_idx}: "
                        f"'{total_col}' - sum({list(part_cols)}) = {residual:g} < {min_cell_size}."
                    )


def collapse_small_counts(
    counts: Mapping[str, int],
    min_count: int = AOU_MIN_CELL_SIZE,
    other_label: str = "Other / Unknown (combined)",
) -> dict[str, int]:
    """Collapse categories below ``min_count`` so neither cells nor residuals fall below threshold.

    If the combined small-count bucket itself is nonzero and below ``min_count``, it is merged
    with the smallest remaining category so no single suppressed cell can be back-calculated.
    """
    clean = {str(k): int(v) for k, v in counts.items() if int(v) > 0}
    if not clean:
        return {}

    total = sum(clean.values())
    if total < min_count:
        raise AoUComplianceError(
            f"Total count ({total}) is below AoU minimum cell size ({min_count}); cannot report."
        )

    large: dict[str, int] = {}
    small_sum = 0
    for key, val in clean.items():
        if val < min_count:
            small_sum += val
        else:
            large[key] = val

    if small_sum == 0:
        return large

    if small_sum < min_count and large:
        # Merge with the smallest >= min_count category to prevent back-calculation
        smallest_key = min(large, key=lambda k: large[k])
        merged_val = large.pop(smallest_key) + small_sum
        merged_key = f"{smallest_key} / {other_label}"
        large[merged_key] = merged_val
        return large

    if other_label in large:
        large[other_label] += small_sum
    else:
        large[other_label] = small_sum
    return large
