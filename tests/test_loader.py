import pytest

from cleaner.loader import load_csv, DatasetLoadError


def test_valid_csv_loading():

    content = b"name,age\nAlice,25\nBob,30\n"

    dataframe, metadata = load_csv(content, "sample.csv")

    assert dataframe.shape == (2, 2)
    assert metadata.row_count == 2
    assert metadata.column_count == 2
    assert metadata.columns == ["name", "age"]
    assert dataframe.iloc[0]["name"] == "Alice"


def test_original_values_are_preserved():

    content = (
        b"id,code,amount,reason\n"
        b"00125,NA,1.00,\n"
    )

    dataframe, _ = load_csv(content, "sample.csv")

    assert dataframe.iloc[0]["id"] == "00125"
    assert dataframe.iloc[0]["code"] == "NA"
    assert dataframe.iloc[0]["amount"] == "1.00"
    assert dataframe.iloc[0]["reason"] == ""


@pytest.mark.parametrize(
    "content,filename",
    [
        (b"", "empty.csv"),
        (b"name,age\n", "headers_only.csv"),
        (b"name,name\nAlice,Bob\n", "duplicate_headers.csv"),
        (b"name,\nAlice,25\n", "empty_header.csv"),
        (b"name,age\nAlice,25,extra\n", "invalid.csv"),
        (b"name,age\nAlice\n", "missing_field.csv"),
        (b'name,age\n"Alice,25\n', "malformed.csv"),
        (b"name,age\nAlice,25\n", "sample.xlsx"),
    ],
)
def test_invalid_csv_rejected(content, filename):

    with pytest.raises(DatasetLoadError):
        load_csv(content, filename)


def test_file_size_limit(monkeypatch):

    monkeypatch.setattr(
        "cleaner.loader.MAX_FILE_SIZE_BYTES", 5
    )

    with pytest.raises(DatasetLoadError):
        load_csv(b"name\nAlice\n", "large.csv")


def test_row_limit(monkeypatch):

    monkeypatch.setattr(
        "cleaner.loader.MAX_ROWS", 1
    )

    content = b"name\nAlice\nBob\n"

    with pytest.raises(DatasetLoadError):
        load_csv(content, "too_many_rows.csv")


def test_column_limit(monkeypatch):

    monkeypatch.setattr(
        "cleaner.loader.MAX_COLUMNS", 1
    )

    content = b"name,age\nAlice,25\n"

    with pytest.raises(DatasetLoadError):
        load_csv(content, "too_many_columns.csv")


def test_windows_encoding():

    content = "name,city\nAlice,Montréal\n".encode("cp1252")

    dataframe, metadata = load_csv(content, "sample.csv")

    assert dataframe.iloc[0]["city"] == "Montréal"
    assert metadata.encoding == "cp1252"