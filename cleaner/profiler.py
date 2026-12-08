import re

import numpy as np
import pandas as pd

from cleaner.schemas import (
    ColumnProfile,
    DatasetProfile,
    SemanticType,
)


def missing_mask(series: pd.Series) -> pd.Series:
    """Detect empty and whitespace-only values."""

    text = series.astype("string")

    return text.isna() | text.str.strip().eq("").fillna(False)


def numeric_view(series: pd.Series) -> pd.Series:
    """Create a temporary numerical representation."""

    text = series.astype("string").str.strip()

    numeric = pd.to_numeric(text, errors="coerce")

    return numeric.replace([np.inf, -np.inf], np.nan)


def date_view(series: pd.Series) -> pd.Series:
    """Detect supported date-like representations."""

    text = series.astype("string").str.strip()

    date_pattern = (
        r"^(?:\d{4}[-/]\d{1,2}[-/]\d{1,2}"
        r"|\d{1,2}[-/]\d{1,2}[-/]\d{4})$"
    )

    candidates = text.where(
        text.str.fullmatch(date_pattern, na=False)
    )

    return pd.to_datetime(
        candidates,
        format="mixed",
        errors="coerce",
    )


def infer_semantic_type(
    column_name: str,
    values: pd.Series,
    numeric_ratio: float,
    date_ratio: float,
) -> SemanticType:

    if values.empty:
        return SemanticType.UNKNOWN

    name = re.sub(
        r"([a-z0-9])([A-Z])",
        r"\1_\2",
        column_name,
    ).lower()

    name_tokens = set(re.split(r"[^a-z0-9]+", name))

    identifier_tokens = {
        "id",
        "identifier",
        "code",
        "sku",
        "zip",
        "zipcode",
        "postal",
        "phone",
        "pincode",
    }

    if name_tokens & identifier_tokens:
        return SemanticType.IDENTIFIER

    # Leading zeros may indicate meaningful identifiers.
    leading_zero_ratio = float(
        values.str.fullmatch(
            r"0\d+",
            na=False,
        ).mean()
    )

    if leading_zero_ratio >= 0.5:
        return SemanticType.IDENTIFIER

    if numeric_ratio >= 0.8:
        return SemanticType.NUMERIC

    if date_ratio >= 0.8:
        return SemanticType.DATE

    unique_count = values.nunique()
    unique_ratio = unique_count / len(values)

    if unique_count <= 20 or unique_ratio <= 0.2:
        return SemanticType.CATEGORICAL

    return SemanticType.TEXT


def profile_column(
    column_name: str,
    series: pd.Series,
) -> ColumnProfile:

    text = series.astype("string")

    missing = missing_mask(text)

    values = text.loc[~missing]

    total_count = len(text)
    missing_count = int(missing.sum())

    numeric = numeric_view(values)
    dates = date_view(values)

    if len(values) > 0:
        numeric_ratio = float(numeric.notna().mean())
        date_ratio = float(dates.notna().mean())
    else:
        numeric_ratio = 0.0
        date_ratio = 0.0

    semantic_type = infer_semantic_type(
        column_name,
        values,
        numeric_ratio,
        date_ratio,
    )

    numeric_statistics = None

    if semantic_type == SemanticType.NUMERIC:

        valid_numeric = numeric.dropna()

        if not valid_numeric.empty:

            statistics = {
                "min": valid_numeric.min(),
                "max": valid_numeric.max(),
                "mean": valid_numeric.mean(),
                "median": valid_numeric.median(),
                "std": valid_numeric.std(ddof=0),
                "q1": valid_numeric.quantile(0.25),
                "q3": valid_numeric.quantile(0.75),
            }

            numeric_statistics = {
                key: float(value)
                for key, value in statistics.items()
                if np.isfinite(value)
            }

    top_values = {
        str(value): int(count)
        for value, count in (
            values.value_counts().head(5).items()
        )
    }

    return ColumnProfile(
        name=column_name,
        semantic_type=semantic_type,
        total_count=total_count,
        missing_count=missing_count,
        missing_percentage=round(
            missing_count / total_count * 100,
            2,
        ) if total_count else 0.0,
        unique_count=int(values.nunique()),
        numeric_ratio=round(numeric_ratio, 4),
        date_ratio=round(date_ratio, 4),
        sample_values=[
            str(value)
            for value in values.drop_duplicates().head(5)
        ],
        top_values=top_values,
        numeric_statistics=numeric_statistics,
    )


def profile_dataset(
    dataframe: pd.DataFrame,
) -> DatasetProfile:

    column_profiles = [
        profile_column(column, dataframe[column])
        for column in dataframe.columns
    ]

    return DatasetProfile(
        row_count=len(dataframe),
        column_count=len(dataframe.columns),
        duplicate_row_count=int(
            dataframe.duplicated().sum()
        ),
        total_missing_values=sum(
            profile.missing_count
            for profile in column_profiles
        ),
        columns=column_profiles,
    )