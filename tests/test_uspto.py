import os

import pandas as pd
import py7zr
import pytest
from requests.exceptions import HTTPError

from rxnutils.data.uspto.combine import main as combine_uspto
from rxnutils.data.uspto.download import _download_file
from rxnutils.data.uspto.download import main as download_uspto
from rxnutils.data.uspto.uspto_yield import UsptoYieldCuration


def test_combine_uspto(shared_datadir):
    combine_uspto(["--filenames", "uspto_example_reactions.rsmi", "--folder", str(shared_datadir)])

    data = pd.read_csv(shared_datadir / "uspto_data.csv", sep="\t")

    assert len(data) == 9
    assert data.columns.to_list() == ["ID", "Year", "ReactionSmiles"]
    assert data["ID"].to_list()[:2] == ["US03930836;;0", "US03930836;;1"]


def test_uspto_yield_curation():

    data = pd.DataFrame(
        {
            "TextMinedYield": [
                "~10",
                "50%",
                ">40",
                ">=50",
                "<30",
                "20 to 50",
                "-50",
                "100",
                "50",
                "",
                "",
            ],
            "CalculatedYield": [
                "12%",
                "110",
                "40",
                "51",
                "",
                "40",
                "-40",
                "120",
                "40",
                "70",
                "",
            ],
        }
    )
    action = UsptoYieldCuration()

    data2 = action(data)

    expected = [False] * 6 + [True] + [False] * 3 + [True]
    assert data2["CuratedYield"].isna().tolist() == expected
    assert data2["CuratedYield"].tolist()[:6] == [12, 50, 40, 51, 30, 50]
    assert data2["CuratedYield"].tolist()[7:-1] == [100, 50, 70]


@pytest.fixture
def uspto_archive(local_http_server, mocker, tmp_path):
    """Serve a small 7z archive in place of the Figshare files"""
    source = tmp_path / "source.7z"
    with py7zr.SevenZipFile(source, mode="w") as archive:
        archive.writestr("new content", "reactions.rsmi")
    local_http_server.routes["/file"] = (200, source.read_bytes())
    mocker.patch(
        "rxnutils.data.uspto.download.FILES_TO_DOWNLOAD",
        [{"filename": "reactions.rsmi.7z", "url": f"{local_http_server.url}/file"}],
    )
    folder = tmp_path / "download"
    folder.mkdir()
    return folder


def test_download_file(local_http_server, tmp_path):
    # Not a multiple of the chunk size used when streaming
    content = os.urandom(100 * 1024 + 7)
    local_http_server.routes["/file"] = (200, content)
    filename = tmp_path / "file.bin"

    _download_file(f"{local_http_server.url}/file", filename)

    assert filename.read_bytes() == content


def test_download_file_not_found(local_http_server, tmp_path):
    filename = tmp_path / "file.bin"

    with pytest.raises(HTTPError, match="404"):
        _download_file(f"{local_http_server.url}/missing", filename)

    assert not filename.exists()


def test_download_uspto(uspto_archive):
    download_uspto(["--folder", str(uspto_archive)])

    assert (uspto_archive / "reactions.rsmi.7z").exists()
    assert (uspto_archive / "reactions.rsmi").read_text() == "new content"


def test_download_uspto_existing_file(uspto_archive, local_http_server):
    existing = uspto_archive / "reactions.rsmi.7z"
    existing.write_bytes(b"existing")

    download_uspto(["--folder", str(uspto_archive)])

    assert existing.read_bytes() == b"existing"
    assert local_http_server.received == []

    download_uspto(["--folder", str(uspto_archive), "--overwrite"])

    assert len(local_http_server.received) == 1
    assert (uspto_archive / "reactions.rsmi").read_text() == "new content"
