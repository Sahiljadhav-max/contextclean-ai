

import csv
from io import StringIO
from pathlib import Path

import pandas as pd

from cleaner.config import (
    MAX_FILE_SIZE_BYTES,
    MAX_FILE_SIZE_MB,
    MAX_ROWS,
    MAX_COLUMNS,
)
from cleaner.schemas import DatasetMetadata


class DatasetLoadError(ValueError):
    """Raised when an uploaded dataset cannot be loaded safely."""


def load_csv(
    file_content: bytes,
    filename: str,
) -> tuple[pd.DataFrame, DatasetMetadata]:

    # Validate file extension
    if Path(filename).suffix.lower() != ".csv":
        raise DatasetLoadError("Only CSV files are supported.")

    # Validate file content
    if not file_content:
        raise DatasetLoadError("The uploaded file is empty.")

    # Validate file size
    if len(file_content) > MAX_FILE_SIZE_BYTES:
        raise DatasetLoadError(
            f"File size exceeds the {MAX_FILE_SIZE_MB} MB limit."
        )

    # Decode file content
    try:
        decoded_content = file_content.decode("utf-8-sig")
        encoding = "utf-8-sig"

    except UnicodeDecodeError:
        try:
            decoded_content = file_content.decode("cp1252")
            encoding = "cp1252"

        except UnicodeDecodeError as exc:
            raise DatasetLoadError(
                "Unsupported file encoding."
            ) from exc

    if "\x00" in decoded_content:
        raise DatasetLoadError(
            "The file contains invalid null characters."
        )

    # Validate CSV structure
    try:
        reader = csv.reader(
            StringIO(decoded_content, newline=""),
            strict=True,
        )

        headers = next(reader, None)

        if not headers:
            raise DatasetLoadError(
                "The CSV file does not contain column headers."
            )

        if any(not column.strip() for column in headers):
            raise DatasetLoadError(
                "The CSV contains empty column names."
            )

        if len(set(headers)) != len(headers):
            raise DatasetLoadError(
                "The CSV contains duplicate column names."
            )

        if len(headers) > MAX_COLUMNS:
            raise DatasetLoadError(
                f"Dataset exceeds the {MAX_COLUMNS} column limit."
            )

        records = []

        for row in reader:

            # Ignore completely blank physical lines
            if not row:
                continue

            if len(row) != len(headers):
                raise DatasetLoadError(
                    f"Inconsistent number of fields near "
                    f"CSV line {reader.line_num}."
                )

            records.append(row)

            if len(records) > MAX_ROWS:
                raise DatasetLoadError(
                    f"Dataset exceeds the {MAX_ROWS} row limit."
                )

    except csv.Error as exc:
        raise DatasetLoadError(
            f"Invalid CSV structure: {exc}"
        ) from exc

    if not records:
        raise DatasetLoadError(
            "The dataset contains headers but no data rows."
        )

    # Preserve original field values
    dataframe = pd.DataFrame(
        records,
        columns=headers,
        dtype="string",
    )

    # Generate dataset metadata
    metadata = DatasetMetadata(
        filename=filename,
        row_count=len(dataframe),
        column_count=len(dataframe.columns),
        columns=dataframe.columns.tolist(),
        file_size_bytes=len(file_content),
        encoding=encoding,
    )

    return dataframe, metadata