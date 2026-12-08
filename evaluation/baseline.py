import re

from datetime import datetime
from decimal import Decimal, InvalidOperation

import pandas as pd

from cleaner.profiler import (
    profile_dataset,
    missing_mask,
    numeric_view,
)

from cleaner.schemas import SemanticType


def format_number(value):

    number = Decimal(str(value))

    if number == 0:

        return "0"

    return format(number.normalize(), "f")


def normalize_numeric_value(value):

    text = str(value).strip()

    # Accept only unambiguous thousands separators.

    if re.fullmatch(
        r"[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?",
        text,
    ):

        try:

            number = Decimal(
                text.replace(",", "")
            )

            if number.is_finite():

                return format_number(number)

        except InvalidOperation:

            pass

    return value


def normalize_date_value(value):

    text = str(value).strip()

    # Normalize only unambiguous year-first dates.

    if not re.fullmatch(
        r"\d{4}[-/]\d{1,2}[-/]\d{1,2}",
        text,
    ):

        return value

    normalized = text.replace("/", "-")

    try:

        parsed = datetime.strptime(
            normalized,
            "%Y-%m-%d",
        )

        return parsed.strftime("%Y-%m-%d")

    except ValueError:

        return value


def normalize_categories(series):

    result = series.copy()

    valid_values = result[
        ~missing_mask(result)
    ]

    groups = {}

    for value in valid_values:

        text = str(value)

        key = text.casefold()

        if key not in groups:

            groups[key] = {}

        groups[key][text] = (
            groups[key].get(text, 0) + 1
        )

    mapping = {}

    for variants in groups.values():

        if len(variants) < 2:

            continue

        # Select the most frequent representation.
        # Ties are resolved by first appearance.

        canonical = max(
            variants,
            key=variants.get,
        )

        for variant in variants:

            mapping[variant] = canonical

    return result.map(
        lambda value: mapping.get(
            value,
            value,
        )
    )


def impute_missing_values(
    series,
    semantic_type,
):

    result = series.copy()

    missing = missing_mask(result)

    if not missing.any():

        return result

    if semantic_type == SemanticType.NUMERIC:

        numeric = numeric_view(result)

        valid = numeric.dropna()

        if valid.empty:

            return result

        replacement = format_number(
            valid.median()
        )

    else:

        valid = result[~missing]

        if valid.empty:

            return result

        modes = valid.mode()

        if modes.empty:

            return result

        replacement = str(modes.iloc[0])

    result.loc[missing] = replacement

    return result


def clip_numerical_outliers(series):

    result = series.copy()

    numeric = numeric_view(result)

    valid = numeric.dropna()

    if len(valid) < 4:

        return result

    q1 = valid.quantile(0.25)

    q3 = valid.quantile(0.75)

    iqr = q3 - q1

    if iqr <= 0:

        return result

    lower_bound = q1 - 1.5 * iqr

    upper_bound = q3 + 1.5 * iqr

    if not (
        Decimal(str(lower_bound)).is_finite()
        and Decimal(str(upper_bound)).is_finite()
    ):

        return result

    lower_mask = numeric < lower_bound

    upper_mask = numeric > upper_bound

    if lower_mask.any():

        result.loc[lower_mask] = format_number(
            lower_bound
        )

    if upper_mask.any():

        result.loc[upper_mask] = format_number(
            upper_bound
        )

    return result


def clean_baseline(dataframe):

    # Preserve the original dataset.

    cleaned = dataframe.copy(deep=True)

    profile = profile_dataset(dataframe)

    semantic_types = {
        column.name: column.semantic_type
        for column in profile.columns
    }

    # Step 1: Remove exact duplicate records.
    # Keep original row indices.

    cleaned = cleaned.drop_duplicates(
        keep="first"
    ).copy()

    # Step 2: Normalize whitespace and formats.

    for column in cleaned.columns:

        semantic_type = semantic_types[column]

        if semantic_type == SemanticType.IDENTIFIER:

            continue

        cleaned[column] = cleaned[column].map(
            lambda value: (
                value.strip()
                if isinstance(value, str)
                else value
            )
        )

        if semantic_type == SemanticType.CATEGORICAL:

            cleaned[column] = normalize_categories(
                cleaned[column]
            )

        elif semantic_type == SemanticType.NUMERIC:

            cleaned[column] = cleaned[column].map(
                normalize_numeric_value
            )

        elif semantic_type == SemanticType.DATE:

            cleaned[column] = cleaned[column].map(
                normalize_date_value
            )

    # Step 3: Conventional missing-value imputation.

    for column in cleaned.columns:

        semantic_type = semantic_types[column]

        if semantic_type in {
            SemanticType.NUMERIC,
            SemanticType.CATEGORICAL,
            SemanticType.DATE,
        }:

            cleaned[column] = impute_missing_values(
                cleaned[column],
                semantic_type,
            )

    # Step 4: Conventional IQR outlier clipping.

    for column in cleaned.columns:

        if (
            semantic_types[column]
            == SemanticType.NUMERIC
        ):

            cleaned[column] = clip_numerical_outliers(
                cleaned[column]
            )

    return cleaned