import pandas as pd

from pandas.testing import assert_frame_equal

from cleaner.schemas import SemanticType

from evaluation.baseline import (
    clean_baseline,
    normalize_numeric_value,
    normalize_date_value,
    normalize_categories,
    impute_missing_values,
    clip_numerical_outliers,
)


def test_numeric_thousands_separator():

    assert normalize_numeric_value(
        "1,499"
    ) == "1499"


def test_numeric_decimal_preservation():

    assert normalize_numeric_value(
        "1,499.50"
    ) == "1499.5"


def test_ambiguous_numeric_format_preserved():

    assert normalize_numeric_value(
        "1,49"
    ) == "1,49"


def test_date_normalization():

    assert normalize_date_value(
        "2026/11/10"
    ) == "2026-11-10"


def test_ambiguous_date_preserved():

    assert normalize_date_value(
        "03/04/2026"
    ) == "03/04/2026"


def test_invalid_date_preserved():

    assert normalize_date_value(
        "2026/02/30"
    ) == "2026/02/30"


def test_category_normalization():

    series = pd.Series([
        "Electronics",
        "electronics",
        "Electronics",
    ])

    result = normalize_categories(series)

    assert result.tolist() == [
        "Electronics",
        "Electronics",
        "Electronics",
    ]


def test_category_tie_first_appearance():

    series = pd.Series([
        "completed",
        "Completed",
    ])

    result = normalize_categories(series)

    assert result.tolist() == [
        "completed",
        "completed",
    ]


def test_numeric_median_imputation():

    series = pd.Series([
        "10",
        "20",
        "",
        "30",
    ])

    result = impute_missing_values(
        series,
        SemanticType.NUMERIC,
    )

    assert result.tolist() == [
        "10",
        "20",
        "20",
        "30",
    ]


def test_categorical_mode_imputation():

    series = pd.Series([
        "North",
        "",
        "North",
        "South",
    ])

    result = impute_missing_values(
        series,
        SemanticType.CATEGORICAL,
    )

    assert result.tolist() == [
        "North",
        "North",
        "North",
        "South",
    ]


def test_date_mode_imputation():

    series = pd.Series([
        "2026-01-01",
        "",
        "2026-01-01",
    ])

    result = impute_missing_values(
        series,
        SemanticType.DATE,
    )

    assert result.tolist() == [
        "2026-01-01",
        "2026-01-01",
        "2026-01-01",
    ]


def test_all_missing_values_preserved():

    series = pd.Series(["", "", ""])

    result = impute_missing_values(
        series,
        SemanticType.NUMERIC,
    )

    assert result.tolist() == [
        "",
        "",
        "",
    ]


def test_iqr_outlier_clipping():

    series = pd.Series([
        "10",
        "11",
        "12",
        "13",
        "1000",
    ])

    result = clip_numerical_outliers(
        series
    )

    assert result.tolist() == [
        "10",
        "11",
        "12",
        "13",
        "16",
    ]


def test_insufficient_outlier_data():

    series = pd.Series([
        "10",
        "20",
        "1000",
    ])

    result = clip_numerical_outliers(
        series
    )

    assert result.equals(series)


def test_zero_iqr_preserved():

    series = pd.Series([
        "10",
        "10",
        "10",
        "10",
        "1000",
    ])

    result = clip_numerical_outliers(
        series
    )

    assert result.equals(series)


def test_duplicate_removal():

    dataframe = pd.DataFrame({
        "order_id": ["001", "002", "001"],
        "status": [
            "Completed",
            "Cancelled",
            "Completed",
        ],
    })

    result = clean_baseline(dataframe)

    assert len(result) == 2

    assert result.index.tolist() == [0, 1]


def test_identifier_protection():

    dataframe = pd.DataFrame({
        "product_id": [
            "001",
            "002",
            "003",
        ],
        "category": [
            " Electronics ",
            "Electronics",
            "electronics",
        ],
    })

    result = clean_baseline(dataframe)

    assert result["product_id"].tolist() == [
        "001",
        "002",
        "003",
    ]


def test_conflicting_identifiers_not_removed():

    dataframe = pd.DataFrame({
        "order_id": ["001", "001"],
        "status": [
            "Completed",
            "Cancelled",
        ],
    })

    result = clean_baseline(dataframe)

    assert len(result) == 2


def test_original_dataframe_unchanged():

    dataframe = pd.DataFrame({
        "order_id": [
            "001",
            "002",
            "001",
        ],
        "status": [
            " Completed ",
            "completed",
            " Completed ",
        ],
    })

    original = dataframe.copy(deep=True)

    clean_baseline(dataframe)

    assert_frame_equal(
        dataframe,
        original,
    )


def test_column_preservation():

    dataframe = pd.DataFrame({
        "order_id": ["001", "002"],
        "status": ["Completed", "completed"],
        "amount": ["100", "200"],
    })

    result = clean_baseline(dataframe)

    assert list(result.columns) == list(
        dataframe.columns
    )


def test_original_row_index_preservation():

    dataframe = pd.DataFrame({
        "order_id": ["001", "001", "002"],
        "status": [
            "Completed",
            "Completed",
            "Cancelled",
        ],
    })

    result = clean_baseline(dataframe)

    assert result.index.tolist() == [0, 2]


def test_baseline_deterministic_execution():

    dataframe = pd.DataFrame({
        "order_id": [
            "001",
            "002",
            "003",
        ],
        "status": [
            "Completed",
            "completed",
            " Completed ",
        ],
        "amount": [
            "100",
            "",
            "200",
        ],
    })

    first = clean_baseline(dataframe)

    second = clean_baseline(dataframe)

    assert_frame_equal(first, second)