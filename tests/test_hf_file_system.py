import copy
import datetime
import io
import multiprocessing
import multiprocessing.pool
import os
import pickle
import tempfile
import threading
import time
from pathlib import Path
from typing import Iterable, Optional, Type
from unittest.mock import Mock, patch

import fsspec
import pytest

from huggingface_hub import HfApi, constants, hf_file_system
from huggingface_hub._commit_api import CommitOperationAdd
from huggingface_hub.errors import BucketNotFoundError, RepositoryNotFoundError, RevisionNotFoundError
from huggingface_hub.hf_api import RepoFile, RepoFolder
from huggingface_hub.hf_file_system import (
    HfFileSystem,
    HfFileSystemFile,
    HfFileSystemResolvedBucketPath,
    HfFileSystemResolvedRepositoryPath,
    HfFileSystemStreamFile,
)

from .conftest import RepoFactory
from .testing_constants import ENDPOINT_STAGING, TOKEN, USER
from .testing_utils import OfflineSimulationMode, offline, repo_name


class _HfFileSystemBaseTests:
    __test__ = False
    api = HfApi(endpoint=ENDPOINT_STAGING, token=TOKEN)
    http_url_path_prefix: str
    hffs: HfFileSystem
    hf_path: str
    readme_file_path: str
    readme_file: str
    text_file_path: str
    text_file: str

    @pytest.fixture(scope="class", autouse=True)
    def _register_hf_file_system(self):
        """Register `HfFileSystem` as a `fsspec` filesystem if not already registered."""
        if HfFileSystem.protocol not in fsspec.available_protocols():
            fsspec.register_implementation(HfFileSystem.protocol, HfFileSystem)

    def _check_info_not_expanded(self, info):
        raise NotImplementedError

    def _check_info_expanded(self, info):
        raise NotImplementedError

    def _check_info_fields(self, info):
        raise NotImplementedError


class _HfFileSystemBaseROTests(_HfFileSystemBaseTests):
    def test_info(self):
        root_dir = self.hffs.info(self.hf_path)
        assert root_dir["type"] == "directory"
        assert root_dir["size"] == 0
        assert root_dir["name"] == self.hf_path
        self._check_info_not_expanded(root_dir)
        self._check_info_fields(root_dir)

        data_dir = self.hffs.info(self.hf_path + "/data")
        assert data_dir["type"] == "directory"
        assert data_dir["size"] == 0
        assert data_dir["name"].endswith("/data")
        self._check_info_not_expanded(data_dir)
        self._check_info_fields(data_dir)

        text_data_file = self.hffs.info(self.text_file)
        assert text_data_file["type"] == "file"
        assert text_data_file["name"].endswith("/data/text_data.txt")
        self._check_info_not_expanded(text_data_file)
        self._check_info_fields(text_data_file)

        # cached info
        assert self.hffs.info(self.text_file) == text_data_file

    def test_glob(self):
        assert self.hffs.glob(self.readme_file) == [self.readme_file]
        assert sorted(self.hffs.glob(self.hf_path + "/*")) == sorted([self.readme_file, self.hf_path + "/data"])
        assert sorted(self.hffs.glob(self.hf_path + "/doesnt-exist/*")) == []
        assert sorted(self.hffs.glob(self.hf_path + "/doesnt/exist/at/all/*")) == []

    def test_url(self):
        assert (
            self.hffs.url(self.text_file)
            == f"{ENDPOINT_STAGING}/{self.hf_path}/resolve/{self.http_url_path_prefix}data/text_data.txt"
        )
        assert (
            self.hffs.url(self.hf_path + "/data")
            == f"{ENDPOINT_STAGING}/{self.hf_path}/tree/{self.http_url_path_prefix}data"
        )

    def test_file_type(self):
        assert self.hffs.isdir(self.hf_path + "/data") and not self.hffs.isdir(self.readme_file)
        assert self.hffs.isfile(self.text_file) and not self.hffs.isfile(self.hf_path + "/data")

    def test_read_file(self):
        with self.hffs.open(self.text_file, "r") as f:
            assert isinstance(f, io.TextIOWrapper)
            assert isinstance(f.buffer, HfFileSystemFile)
            assert f.read() == "dummy text data"
            assert f.read() == ""

    def test_stream_file(self):
        with self.hffs.open(self.hf_path + "/data/binary_data.bin", block_size=0) as f:
            assert isinstance(f, HfFileSystemStreamFile)
            assert f.read() == b"dummy binary data"
            assert f.read() == b""

    def test_stream_file_size(self):
        # `.size` is resolved lazily: no `.info()` call on open, a single one on first access
        with patch.object(self.hffs, "info", wraps=self.hffs.info) as info_mock:
            with self.hffs.open(self.hf_path + "/data/binary_data.bin", block_size=0) as f:
                info_mock.assert_not_called()
                assert f.size == 17
                assert f.size == 17
                info_mock.assert_called_once()
                assert f.read() == b"dummy binary data"

    def test_stream_file_size_given_by_caller(self):
        with patch.object(self.hffs, "info", wraps=self.hffs.info) as info_mock:
            with self.hffs.open(self.hf_path + "/data/binary_data.bin", block_size=0, size=17) as f:
                assert f.size == 17
                info_mock.assert_not_called()
                assert f.read() == b"dummy binary data"

    @pytest.mark.parametrize("mode", ["x", "xb"])
    def test_stream_file_rejects_exclusive_write_modes(self, mode):
        with pytest.raises(ValueError, match="only supports reading"):
            self.hffs.open(
                self.hf_path + "/data/binary_data.bin",
                mode=mode,
                block_size=0,
            )

    def test_stream_file_retry(self):
        with self.hffs.open(self.hf_path + "/data/binary_data.bin", block_size=0) as f:
            assert isinstance(f, HfFileSystemStreamFile)
            assert f.read(6) == b"dummy "
            # Simulate that streaming fails mid-way
            f.response = None
            assert f.read(6) == b"binary"
            assert f.response is not None  # a new connection has been created

    def test_stream_file_reuse_response(self):
        with self.hffs.open(self.hf_path + "/data/binary_data.bin", block_size=0) as f:
            assert isinstance(f, HfFileSystemStreamFile)
            assert f.read(6) == b"dummy "
            first_response = f.response
            assert f.read(6) == b"binary"
            assert f.response == first_response

    def _make_stream_file_with_fake_response(self, chunks: Iterable[bytes]):
        """Helper: create iterator from specified chunks to simulate a stream response."""

        class _FakeResponse:
            def __init__(self, chunks: Iterable[bytes]):
                self._chunks = list(chunks)

            def iter_bytes(self):
                return iter(self._chunks)

        f = HfFileSystemStreamFile(self.hffs, self.hf_path + "/data/binary_data.bin")  # dummy
        f.response = _FakeResponse(chunks)
        f._stream_iterator = f.response.iter_bytes()
        return f

    def test_stream_buffer_overflow_leftover_is_buffered(self):
        # When chunk-1 is larger than read(length), the leftover should be buffered
        f = self._make_stream_file_with_fake_response([b"dummy binary", b" data"])
        assert f.read(6) == b"dummy "
        assert f.loc == 6
        assert bytes(f._stream_buffer) == b"binary"
        assert f.read() == b"binary data"
        assert f.loc == 17
        assert bytes(f._stream_buffer) == b""

    def test_stream_read_spans_buffer_and_chunks(self):
        # When there is already a buffer, read() spans the buffer and the chunks
        f = self._make_stream_file_with_fake_response([b"dummy", b"binary"])
        f._stream_buffer.extend(b"12")
        assert f.read(7) == b"12dummy"
        assert f.read() == b"binary"

    def test_stream_read_all_clears_buffer(self):
        # When read(-1) is called, it returns the buffer + all chunks and clears the buffer
        f = self._make_stream_file_with_fake_response([b"dummy", b"binary"])
        f._stream_buffer.extend(b"12")
        assert f.read(-1) == b"12dummybinary"
        assert bytes(f._stream_buffer) == b""

    def test_stream_read_negative_length_reads_all(self):
        # When length < 0, it reads all
        f = self._make_stream_file_with_fake_response([b"dummy"])
        assert f.read(-2) == b"dummy"

    def test_stream_read_partially_consumes_buffer(self):
        # When read() is called with a length shorter than the buffer,
        # it returns the shorter length and the buffer is partially consumed
        f = self._make_stream_file_with_fake_response([])
        f._stream_buffer.extend(b"dummy binary")
        assert f.read(6) == b"dummy "
        assert bytes(f._stream_buffer) == b"binary"

    def test_stream_read_past_eof_returns_shorter_then_empty(self):
        # When read() is called with a length longer than the file, it returns the shorter length and the buffer is empty
        f = self._make_stream_file_with_fake_response([b"dummy", b"binary"])
        assert f.read(100) == b"dummybinary"
        assert f.read(1) == b""

    def test_modified_time(self):
        assert isinstance(self.hffs.modified(self.text_file), datetime.datetime)
        assert isinstance(self.hffs.modified(self.hf_path + "/data"), datetime.datetime)
        # should fail on a non-existing file
        with pytest.raises(FileNotFoundError):
            self.hffs.modified(self.hf_path + "/data/not_existing_file.txt")

    def test_open_if_not_found(self):
        # Regression test: opening a missing file should raise a FileNotFoundError. This was not the case before when
        # opening a file in read mode.
        with pytest.raises(FileNotFoundError):
            self.hffs.open("hf://missing/repo/not_existing_file.txt", mode="r")

        with pytest.raises(FileNotFoundError):
            self.hffs.open("hf://missing/repo/not_existing_file.txt", mode="w")

    def test_initialize_from_fsspec(self):
        fs, _, paths = fsspec.get_fs_token_paths(
            "hf://" + self.text_file,
            storage_options={
                "endpoint": ENDPOINT_STAGING,
                "token": TOKEN,
            },
        )
        assert isinstance(fs, HfFileSystem)
        assert fs._api.endpoint == ENDPOINT_STAGING
        assert fs.token == TOKEN
        assert paths == [self.text_file]

        fs, _, paths = fsspec.get_fs_token_paths("hf://" + self.text_file)
        assert isinstance(fs, HfFileSystem)
        assert paths == [self.text_file]

    def test_list_root_directory(self):
        files = sorted(self.hffs.ls(self.hf_path), key=lambda info: info["name"])
        assert len(files) == 2

        assert files[1]["type"] == "directory"
        assert files[1]["size"] == 0
        assert files[1]["name"].endswith("/data")
        self._check_info_not_expanded(files[1])
        self._check_info_fields(files[1])

        assert files[0]["type"] == "file"
        assert files[0]["name"].endswith(self.readme_file_path)
        self._check_info_not_expanded(files[0])
        self._check_info_fields(files[0])

    def test_list_data_directory(self):
        files = sorted(self.hffs.ls(self.hf_path + "/data"), key=lambda info: info["name"])
        assert len(files) == 2

        assert files[0]["type"] == "file"
        assert files[0]["name"].endswith("/data/binary_data.bin")
        self._check_info_not_expanded(files[0])
        self._check_info_fields(files[0])

        assert files[1]["type"] == "file"
        assert files[1]["name"].endswith("/data/text_data.txt")
        self._check_info_not_expanded(files[1])
        self._check_info_fields(files[1])

    def test_list_data_file(self):
        files = self.hffs.ls(self.text_file)
        assert len(files) == 1

        assert files[0]["type"] == "file"
        assert files[0]["name"].endswith("/data/text_data.txt")
        self._check_info_not_expanded(files[0])
        self._check_info_fields(files[0])

    def test_list_data_directory_after_listing_subpaths(self):
        """Regression test for #5098."""
        data_dir = self.hf_path + "/data"
        self.hffs.ls(self.text_file)
        self.hffs.find(self.hf_path)
        self.hffs.ls(data_dir, refresh=True)
        assert sorted(self.hffs.ls(data_dir, detail=False)) == [data_dir + "/binary_data.bin", self.text_file]

    def test_list_root_directory_no_detail_then_with_detail(self):
        files = sorted(self.hffs.ls(self.hf_path, detail=False))
        assert len(files) == 2
        assert files[1].endswith("/data") and files[0].endswith(self.readme_file_path)
        self._check_info_not_expanded(self.hffs.dircache[self.hf_path][0])

        files = sorted(self.hffs.ls(self.hf_path, detail=True), key=lambda info: info["name"])
        assert len(files) == 2
        assert files[1]["name"].endswith("/data") and files[0]["name"].endswith(self.readme_file_path)
        self._check_info_not_expanded(self.hffs.dircache[self.hf_path][0])

        files = sorted(self.hffs.ls(self.hf_path, detail=True, expand_info=True), key=lambda info: info["name"])
        assert len(files) == 2
        assert files[1]["name"].endswith("/data") and files[0]["name"].endswith(self.readme_file_path)
        self._check_info_expanded(self.hffs.dircache[self.hf_path][0])

    def test_find_root_directory(self):
        files = self.hffs.find(self.hf_path, detail=False)
        assert files == (
            sorted(self.hffs.ls(self.hf_path, detail=False))[:1]
            + sorted(self.hffs.ls(self.hf_path + "/data", detail=False))
        )

        files = self.hffs.find(self.hf_path, detail=True)
        assert files == {
            f["name"]: f
            for f in sorted(self.hffs.ls(self.hf_path, detail=True), key=lambda info: info["name"])[:1]
            + sorted(self.hffs.ls(self.hf_path + "/data", detail=True), key=lambda info: info["name"])
        }

        files_with_dirs = self.hffs.find(self.hf_path, withdirs=True, detail=False)
        assert files_with_dirs == sorted(
            [self.hf_path]
            + self.hffs.ls(self.hf_path, detail=False)
            + self.hffs.ls(self.hf_path + "/data", detail=False)
        )

    def test_find_data_file(self):
        files = self.hffs.find(self.text_file, detail=False)
        assert files == [self.text_file]

        files = self.hffs.find(self.text_file, detail=True)
        assert files == {self.text_file: self.hffs.info(self.text_file)}

    def test_find_maxdepth(self):
        text_file_depth = self.text_file_path.count("/") + 1
        files = self.hffs.find(self.hf_path, detail=False, maxdepth=text_file_depth - 1)
        assert self.text_file not in files
        files = self.hffs.find(self.hf_path, detail=False, maxdepth=text_file_depth)
        assert self.text_file in files
        # we do it again once the cache is updated
        files = self.hffs.find(self.hf_path, detail=False, maxdepth=text_file_depth - 1)
        assert self.text_file not in files

    def test_read_bytes(self):
        data = self.hffs.read_bytes(self.text_file)
        assert data == b"dummy text data"

    def test_read_text(self):
        data = self.hffs.read_text(self.text_file)
        assert data == "dummy text data"

    def test_open_and_read(self):
        with self.hffs.open(self.text_file, "r") as f:
            assert f.read() == "dummy text data"

    def test_partial_read(self):
        # If partial read => should not download whole file
        with patch.object(self.hffs, "get_file") as mock:
            with self.hffs.open(self.text_file, "r") as f:
                assert f.read(5) == "dummy"
            mock.assert_not_called()

    def test_get_file_with_temporary_file(self):
        # Test passing a file object works => happens "in-memory" for posix systems
        with tempfile.TemporaryFile() as temp_file:
            self.hffs.get_file(self.text_file, temp_file)
            temp_file.seek(0)
            assert temp_file.read() == b"dummy text data"

    def test_get_file_without_lpath(self):
        with tempfile.TemporaryFile() as temp_file:
            self.hffs.get_file(self.text_file, outfile=temp_file)
            temp_file.seek(0)
            assert temp_file.read() == b"dummy text data"

    def test_get_file_outfile_takes_precedence_over_filelike_lpath(self):
        with tempfile.TemporaryFile() as lpath, tempfile.TemporaryFile() as outfile:
            self.hffs.get_file(self.text_file, lpath, outfile=outfile)
            outfile.seek(0)
            assert outfile.read() == b"dummy text data"
            assert lpath.tell() == 0

    def test_get_file_without_lpath_and_outfile_raises(self):
        with pytest.raises(ValueError, match="Either `lpath` or `outfile` must be provided"):
            self.hffs.get_file(self.text_file)

    def test_get_file_with_temporary_folder(self):
        # Test passing a file path works
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp_dir:
            temp_file = os.path.join(temp_dir, "temp_file.txt")
            self.hffs.get_file(self.text_file, temp_file)
            with open(temp_file, "rb") as f:
                assert f.read() == b"dummy text data"

    def test_get_file_with_bare_filename(self):
        # Test passing a bare filename works => downloads to the current working directory
        cwd = os.getcwd()
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp_dir:
            os.chdir(temp_dir)
            try:
                self.hffs.get_file(self.text_file, "temp_file.txt")
                with open(os.path.join(temp_dir, "temp_file.txt"), "rb") as f:
                    assert f.read() == b"dummy text data"
            finally:
                os.chdir(cwd)

    def test_get_file_with_kwargs(self):
        # If custom kwargs are passed, the function should still work but defaults to base implementation
        with (
            patch.object(hf_file_system, "http_get") as http_mock,
            patch.object(hf_file_system, "xet_get") as xet_mock,
        ):
            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp_dir:
                temp_file = os.path.join(temp_dir, "temp_file.txt")
                self.hffs.get_file(self.text_file, temp_file, custom_kwarg=123)
            http_mock.assert_not_called()
            xet_mock.assert_not_called()

            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp_dir:
                temp_file = os.path.join(temp_dir, "temp_file.txt")
                self.hffs.get_file(self.text_file, temp_file)
            assert http_mock.call_count + xet_mock.call_count == 1

    def test_get_file_on_folder(self):
        # Test it works with custom kwargs
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp_dir:
            assert not (Path(temp_dir) / "data").exists()
            self.hffs.get_file(self.hf_path + "/data", temp_dir + "/data")
            assert (Path(temp_dir) / "data").exists()

    def test_pickle(self):
        # Test that pickling re-populates the HfFileSystem cache and keeps the instance cache attributes.
        #
        # Two things must hold for this test to be deterministic:
        # 1. The pre-pickle fs must hit an endpoint where `text_file` actually exists, so the initial
        #    `isfile` call resolves cleanly and populates exactly one cache entry. Going against
        #    production would 404 and trigger the namespace fallback in `resolve_path`, adding 2 entries.
        # 2. The pre-pickle fs must NOT be shared via fsspec's instance cache with any sibling test
        #    (e.g. the bucket-based `test_pickle` inherited by `HfFileSystemBucketROTests`), otherwise
        #    leftover `_bucket_exists_cache` / `dircache` entries from that test leak into this one
        #    via the main-thread state-inheritance path in `_Cached.__call__`.
        # `skip_instance_cache=True` guarantees a fresh instance regardless of what earlier tests ran.
        fs = HfFileSystem(endpoint=ENDPOINT_STAGING, token=TOKEN, skip_instance_cache=True)
        fs.isfile(self.text_file)
        pickled = pickle.dumps(fs)
        HfFileSystem.clear_instance_cache()
        with offline(mode=OfflineSimulationMode.CONNECTION_FAILS):
            fs = pickle.loads(pickled)
            assert isinstance(fs, HfFileSystem)
            assert fs in HfFileSystem._cache.values()
            assert self.hf_path + "/data" in fs.dircache
            assert len(list(fs._repo_and_revision_exists_cache) + list(fs._bucket_exists_cache)) == 1
            assert fs.isfile(self.text_file)


class _HfFileSystemBaseRWTests(_HfFileSystemBaseTests):
    def test_remove_file(self):
        self.hffs.rm_file(self.text_file)
        assert self.hffs.glob(self.hf_path + "/data/*") == [self.hf_path + "/data/binary_data.bin"]

    def test_remove_directory(self):
        self.hffs.rm(self.hf_path + "/data", recursive=True)
        assert self.hf_path + "/data" not in self.hffs.ls(self.hf_path)

    def test_write_file(self):
        data = "new text data"
        with self.hffs.open(self.hf_path + "/data/new_text_data.txt", "w") as f:
            f.write(data)
        assert self.hf_path + "/data/new_text_data.txt" in self.hffs.glob(self.hf_path + "/data/*")
        with self.hffs.open(self.hf_path + "/data/new_text_data.txt", "r") as f:
            assert f.read() == data

    def test_write_file_multiple_chunks(self):
        data = "a" * (4 << 20)  # 4MB
        with self.hffs.open(self.hf_path + "/data/new_text_data_big.txt", "w") as f:
            for _ in range(8):  # 32MB in total
                f.write(data)

        assert self.hf_path + "/data/new_text_data_big.txt" in self.hffs.glob(self.hf_path + "/data/*")
        with self.hffs.open(self.hf_path + "/data/new_text_data_big.txt", "r") as f:
            for _ in range(8):
                assert f.read(len(data)) == data

    @pytest.mark.skip("Not implemented yet")
    def test_append_file(self):
        with self.hffs.open(self.text_file, "a") as f:
            f.write(" appended text")

        with self.hffs.open(self.text_file, "r") as f:
            assert f.read() == "dummy text data appended text"

    def test_copy_file(self):
        # Non-LFS file
        self._check_info_fields(self.hffs.info(self.text_file))
        self.hffs.cp_file(self.text_file, self.hf_path + "/data/text_data_copy.txt")
        with self.hffs.open(self.hf_path + "/data/text_data_copy.txt", "r") as f:
            assert f.read() == "dummy text data"
        self._check_info_fields(self.hffs.info(self.hf_path + "/data/text_data_copy.txt"))
        # LFS file
        assert self.hffs.info(self.hf_path + "/data/binary_data.bin") is not None
        self.hffs.cp_file(self.hf_path + "/data/binary_data.bin", self.hf_path + "/data/binary_data_copy.bin")
        with self.hffs.open(self.hf_path + "/data/binary_data_copy.bin", "rb") as f:
            assert f.read() == b"dummy binary data"
        self._check_info_fields(self.hffs.info(self.hf_path + "/data/binary_data_copy.bin"))

    def test_pipe_file_and_batch(self):
        path = self.hf_path + "/data/piped.txt"
        self.hffs.pipe_file(path, b"piped data")
        assert self.hffs.cat(path) == b"piped data"
        with pytest.raises(FileExistsError):
            self.hffs.pipe_file(path, b"other", mode="create")
        self.hffs.write_bytes(self.hf_path + "/data/written.txt", b"written data")
        assert self.hffs.cat(self.hf_path + "/data/written.txt") == b"written data"

        batch = {
            self.hf_path + "/data/batch/one.txt": b"one",
            self.hf_path + "/data/batch/nested/two.txt": b"two",
        }
        self.hffs.pipe(batch)
        for p, expected in batch.items():
            assert self.hffs.cat(p) == expected
        with pytest.raises(FileExistsError):
            self.hffs.pipe(
                {self.hf_path + "/data/batch/new.txt": b"new", self.hf_path + "/data/batch/one.txt": b"dup"},
                mode="create",
            )
        assert not self.hffs.exists(self.hf_path + "/data/batch/new.txt", refresh=True)

    def test_put_file_and_batch(self, tmp_path):
        src = tmp_path / "src"
        (src / "sub").mkdir(parents=True)
        (src / "a.txt").write_bytes(b"alpha")
        (src / "sub" / "b.txt").write_bytes(b"beta")

        dst_single = self.hf_path + "/data/put_single.txt"
        self.hffs.put_file(src / "a.txt", dst_single)
        assert self.hffs.cat(dst_single) == b"alpha"
        with pytest.raises(FileExistsError):
            self.hffs.put_file(src / "a.txt", dst_single, mode="create")

        dst_dir = self.hf_path + "/data/put_dir"
        self.hffs.put(str(src) + "/", dst_dir, recursive=True)
        assert self.hffs.cat(dst_dir + "/a.txt") == b"alpha"
        assert self.hffs.cat(dst_dir + "/sub/b.txt") == b"beta"

        out_dir = tmp_path / "downloaded"
        self.hffs.get(dst_dir + "/", str(out_dir), recursive=True)
        assert (out_dir / "a.txt").read_bytes() == b"alpha"
        assert (out_dir / "sub" / "b.txt").read_bytes() == b"beta"

        copied_dir = self.hf_path + "/data/copied_dir"
        self.hffs.copy(dst_dir + "/", copied_dir, recursive=True)
        assert self.hffs.cat(copied_dir + "/a.txt") == b"alpha"
        assert self.hffs.cat(copied_dir + "/sub/b.txt") == b"beta"

        moved_dir = self.hf_path + "/data/moved_dir"
        self.hffs.mv(copied_dir, moved_dir, recursive=True)
        assert not self.hffs.exists(copied_dir, refresh=True)
        assert self.hffs.cat(moved_dir + "/a.txt") == b"alpha"
        assert self.hffs.cat(moved_dir + "/sub/b.txt") == b"beta"

        self.hffs.rm([moved_dir + "/a.txt", moved_dir + "/sub/b.txt"])
        assert not self.hffs.exists(moved_dir + "/a.txt", refresh=True)
        assert not self.hffs.exists(moved_dir + "/sub/b.txt", refresh=True)


class _HfFileSystemRepositoryChecks:
    __test__ = False
    http_url_path_prefix = "main/"

    def _check_info_not_expanded(self, info):
        assert info["last_commit"] is None

    def _check_info_expanded(self, info):
        assert info["last_commit"] is not None

    def _check_info_fields(self, info):
        if info["type"] == "file":
            assert info["blob_id"] is not None
            assert info["size"] > 0  # not empty
            assert "security" in info  # the staging endpoint does not run security checks
            if info["name"].endswith(".bin"):
                assert info["lfs"] is not None
                assert "sha256" in info["lfs"]
                assert "size" in info["lfs"]
                assert "pointer_size" in info["lfs"]


class _HfFileSystemBucketChecks:
    __test__ = False
    http_url_path_prefix = ""

    def _check_info_not_expanded(self, info):
        pass

    def _check_info_expanded(self, info):
        pass

    def _check_info_fields(self, info):
        is_bucket_root = info["name"].count("/") == 2
        if not is_bucket_root:
            assert info["uploaded_at"] is not None
        if info["type"] == "file":
            assert info["mtime"] is not None
            assert info["size"] > 0  # not empty


# File streaming uses plain HTTP instead of Xet without `hf_xet`.
@pytest.mark.transfer
class TestHfFileSystemRepositoryRO(_HfFileSystemRepositoryChecks, _HfFileSystemBaseROTests):
    __test__ = True

    @pytest.fixture(scope="class", autouse=True)
    def _shared_repo(self, request):
        api = self.api

        # Create dummy repo
        repo_url = api.create_repo(repo_name(), repo_type="dataset")
        try:
            repo_id = repo_url.repo_id
            hf_path = f"datasets/{repo_id}"
            request.cls.repo_id = repo_id
            request.cls.hf_path = hf_path

            # Upload files
            api.upload_file(
                path_or_fileobj=b"dummy binary data on pr",
                path_in_repo="data/binary_data_for_pr.bin",
                repo_id=repo_id,
                repo_type="dataset",
                create_pr=True,
            )
            api.upload_file(
                path_or_fileobj="dummy text data".encode("utf-8"),
                path_in_repo="data/text_data.txt",
                repo_id=repo_id,
                repo_type="dataset",
            )
            api.upload_file(
                path_or_fileobj=b"dummy binary data",
                path_in_repo="data/binary_data.bin",
                repo_id=repo_id,
                repo_type="dataset",
            )
            api.upload_file(
                path_or_fileobj="# Dataset card".encode("utf-8"),
                path_in_repo="README.md",
                repo_id=repo_id,
                repo_type="dataset",
            )
            api.delete_file(
                path_in_repo=".gitattributes",
                repo_id=repo_id,
                repo_type="dataset",
            )

            request.cls.readme_file_path = "README.md"
            request.cls.readme_file = hf_path + "/" + "README.md"
            request.cls.text_file_path = "data/text_data.txt"
            request.cls.text_file = hf_path + "/" + "data/text_data.txt"
            yield
        finally:
            api.delete_repo(repo_id, repo_type="dataset", missing_ok=True)

    @pytest.fixture(autouse=True)
    def _new_hffs(self):
        self.hffs = HfFileSystem(endpoint=ENDPOINT_STAGING, token=TOKEN, skip_instance_cache=True)

    def test_glob_with_revision(self):
        assert sorted(self.hffs.glob(self.hf_path + "/*", revision="main")) == sorted(
            [self.readme_file, self.hf_path + "/data"]
        )
        assert sorted(self.hffs.glob(self.hf_path + "@main" + "/*")) == sorted(
            [self.hf_path + "@main/" + self.readme_file_path, self.hf_path + "@main" + "/data"]
        )
        assert self.hffs.glob(self.hf_path + "@refs%2Fpr%2F1" + "/data/*") == [
            self.hf_path + "@refs%2Fpr%2F1" + "/data/binary_data_for_pr.bin"
        ]
        assert self.hffs.glob(self.hf_path + "@refs/pr/1" + "/data/*") == [
            self.hf_path + "@refs/pr/1" + "/data/binary_data_for_pr.bin"
        ]
        assert self.hffs.glob(self.hf_path + "/data/*", revision="refs/pr/1") == [
            self.hf_path + "@refs/pr/1" + "/data/binary_data_for_pr.bin"
        ]

        self._check_info_not_expanded(
            self.hffs.dircache[self.hf_path + "@main"][0]
        )  # no detail -> no last_commit in cache

        files = self.hffs.glob(self.hf_path + "@main" + "/*", detail=True, expand_info=False)
        assert isinstance(files, dict)
        assert len(files) == 2
        keys = sorted(files)
        assert files[keys[0]]["name"].endswith(self.readme_file_path) and files[keys[1]]["name"].endswith("/data")
        self._check_info_not_expanded(
            self.hffs.dircache[self.hf_path + "@main"][0]
        )  # detail but no expand info -> no last_commit in cache

        files = self.hffs.glob(self.hf_path + "@main" + "/*", detail=True)
        assert isinstance(files, dict)
        assert len(files) == 2
        keys = sorted(files)
        assert files[keys[0]]["name"].endswith(self.readme_file_path) and files[keys[1]]["name"].endswith("/data")
        self._check_info_not_expanded(files[keys[0]])

    def test_read_file_with_revision(self):
        with self.hffs.open(self.hf_path + "/data/binary_data_for_pr.bin", "rb", revision="refs/pr/1") as f:
            assert f.read() == b"dummy binary data on pr"

    @pytest.mark.xet
    def test_get_file_with_xet(self):
        with (
            patch.object(hf_file_system, "xet_get", wraps=hf_file_system.xet_get) as xet_mock,
            tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp_dir,
        ):
            self.hffs.get_file(self.hf_path + "/data/binary_data.bin", f"{temp_dir}/main.bin")
            self.hffs.get_file(self.hf_path + "@refs/pr/1/data/binary_data_for_pr.bin", f"{temp_dir}/pr.bin")
            assert Path(temp_dir, "main.bin").read_bytes() == b"dummy binary data"
            assert Path(temp_dir, "pr.bin").read_bytes() == b"dummy binary data on pr"
        assert xet_mock.call_count == 2

    def test_list_data_directory_with_revision(self):
        files = self.hffs.ls(self.hf_path + "@refs%2Fpr%2F1" + "/data")

        for test_name, files in {
            "quoted_rev_in_path": self.hffs.ls(self.hf_path + "@refs%2Fpr%2F1" + "/data"),
            "rev_in_path": self.hffs.ls(self.hf_path + "@refs/pr/1" + "/data"),
            "rev_as_arg": self.hffs.ls(self.hf_path + "/data", revision="refs/pr/1"),
            "quoted_rev_in_path_and_rev_as_arg": self.hffs.ls(
                self.hf_path + "@refs%2Fpr%2F1" + "/data", revision="refs/pr/1"
            ),
        }.items():
            assert len(files) == 1  # only one file in PR
            assert files[0]["type"] == "file"
            assert files[0]["name"].endswith("/data/binary_data_for_pr.bin")  # PR file
            if "quoted_rev_in_path" in test_name:
                assert "@refs%2Fpr%2F1" in files[0]["name"]
            elif "rev_in_path" in test_name:
                assert "@refs/pr/1" in files[0]["name"]


# Writes go through the LFS upload protocol without `hf_xet`.
@pytest.mark.transfer
class TestHfFileSystemRepositoryRW(_HfFileSystemRepositoryChecks, _HfFileSystemBaseRWTests):
    __test__ = True

    @pytest.fixture(autouse=True)
    def _repo(self):
        self.hffs = HfFileSystem(endpoint=ENDPOINT_STAGING, token=TOKEN, skip_instance_cache=True)

        # Create dummy repo
        repo_url = self.api.create_repo(repo_name(), repo_type="dataset")
        try:
            self.repo_id = repo_url.repo_id
            self.hf_path = f"datasets/{self.repo_id}"

            # Upload files
            self.api.upload_file(
                path_or_fileobj=b"dummy binary data on pr",
                path_in_repo="data/binary_data_for_pr.bin",
                repo_id=self.repo_id,
                repo_type="dataset",
                create_pr=True,
            )
            self.api.upload_file(
                path_or_fileobj="dummy text data".encode("utf-8"),
                path_in_repo="data/text_data.txt",
                repo_id=self.repo_id,
                repo_type="dataset",
            )
            self.api.upload_file(
                path_or_fileobj=b"dummy binary data",
                path_in_repo="data/binary_data.bin",
                repo_id=self.repo_id,
                repo_type="dataset",
            )
            self.api.upload_file(
                path_or_fileobj="# Dataset card".encode("utf-8"),
                path_in_repo="README.md",
                repo_id=self.repo_id,
                repo_type="dataset",
            )
            self.api.delete_file(
                path_in_repo=".gitattributes",
                repo_id=self.repo_id,
                repo_type="dataset",
            )

            self.readme_file_path = "README.md"
            self.readme_file = self.hf_path + "/" + self.readme_file_path
            self.text_file_path = "data/text_data.txt"
            self.text_file = self.hf_path + "/" + self.text_file_path
            yield
        finally:
            self.api.delete_repo(self.repo_id, repo_type="dataset", missing_ok=True)

    def test_remove_file_with_revision(self):
        self.hffs.rm_file(self.hf_path + "@refs/pr/1" + "/data/binary_data_for_pr.bin")
        assert self.hffs.glob(self.hf_path + "@refs/pr/1" + "/data/*") == []

    def test_remove_directory_with_revision(self):
        self.hffs.rm(self.hf_path + "/data", recursive=True)
        assert self.hf_path + "/data" not in self.hffs.ls(self.hf_path)
        self.hffs.rm(self.hf_path + "@refs/pr/1" + "/data", recursive=True)
        assert self.hf_path + "@refs/pr/1" + "/data" not in self.hffs.ls(self.hf_path)

    def test_find_root_directory_with_incomplete_cache(self):
        self.api.upload_file(
            path_or_fileobj=b"dummy text data 2",
            path_in_repo="data/sub_data/text_data2.txt",
            repo_id=self.repo_id,
            repo_type="dataset",
        )

        self.api.upload_file(
            path_or_fileobj=b"dummy binary data 2",
            path_in_repo="data1/binary_data2.bin",
            repo_id=self.repo_id,
            repo_type="dataset",
        )

        # Copy the result to make it robust to the cache modifications
        # See discussion in https://github.com/huggingface/huggingface_hub/pull/2103
        # for info on why this is not done in `HfFileSystem.find` by default
        files = copy.deepcopy(self.hffs.find(self.hf_path, detail=True))

        # some directories not in cache
        self.hffs.dircache.pop(self.hf_path + "/data/sub_data")
        # some files not expanded
        self.hffs.dircache[self.hf_path + "/data"][1]["last_commit"] = None
        out = self.hffs.find(self.hf_path, detail=True)
        assert out == files


@pytest.mark.parametrize("path_in_repo", ["", "file.txt", "path/to/file", "path/to/@not-a-revision.txt"])
@pytest.mark.parametrize(
    "root_path,revision,repo_type,repo_id,resolved_revision",
    [
        # Parse with namespace
        ("username/my_model", None, "model", "username/my_model", "main"),
        ("username/my_model", "dev", "model", "username/my_model", "dev"),
        ("username/my_model@dev", None, "model", "username/my_model", "dev"),
        ("datasets/username/my_dataset", None, "dataset", "username/my_dataset", "main"),
        ("datasets/username/my_dataset", "dev", "dataset", "username/my_dataset", "dev"),
        ("datasets/username/my_dataset@dev", None, "dataset", "username/my_dataset", "dev"),
        # Parse with `refs/convert/parquet` and `refs/pr/(\d)+` revisions.
        # Regression tests for https://github.com/huggingface/huggingface_hub/issues/1710.
        (
            "hf://datasets/username/my_dataset@refs/convert/parquet",
            None,
            "dataset",
            "username/my_dataset",
            "refs/convert/parquet",
        ),
        ("hf://username/my_model@refs/pr/10", None, "model", "username/my_model", "refs/pr/10"),
        ("hf://username/my_model@refs/pr/10", "refs/pr/10", "model", "username/my_model", "refs/pr/10"),
        ("hf://username/my_model@refs%2Fpr%2F10", "refs/pr/10", "model", "username/my_model", "refs/pr/10"),
    ],
)
def test_resolve_path(
    root_path: str,
    revision: Optional[str],
    repo_type: str,
    repo_id: str,
    resolved_revision: str,
    path_in_repo: str,
):
    fs = HfFileSystem()
    path = root_path + "/" + path_in_repo if path_in_repo else root_path

    with mock_repo_info(fs):
        resolved_path = fs.resolve_path(path, revision=revision)
        assert isinstance(resolved_path, HfFileSystemResolvedRepositoryPath)
        assert (
            resolved_path.repo_type,
            resolved_path.repo_id,
            resolved_path.revision,
            resolved_path.path_in_repo,
        ) == (repo_type, repo_id, resolved_revision, path_in_repo)
        if "@" in path and "@not-a-revision" not in path:
            assert resolved_path._raw_revision in path


@pytest.mark.parametrize("root_path", ["buckets/username/my_bucket", "hf://buckets/username/my_bucket"])
@pytest.mark.parametrize("path", ["", "file.txt", "path/to/file", "path/to/@not-a-revision.txt"])
def test_resolve_bucket_path(root_path: str, path: str):
    fs = HfFileSystem()
    bucket_id = "username/my_bucket"
    path = root_path + "/" + path if path else root_path

    with mock_bucket_info(fs):
        resolved_path = fs.resolve_path(path)
        assert isinstance(resolved_path, HfFileSystemResolvedBucketPath)
        assert resolved_path.bucket_id, resolved_path.path == (bucket_id, path)


@pytest.mark.parametrize("path_in_repo", ["", "file.txt", "path/to/file"])
@pytest.mark.parametrize(
    "path,revision,expected_path",
    [
        ("hf://username/my_model@refs/pr/10", None, "username/my_model@refs/pr/10"),
        ("username/my_model", "refs/weirdo", "username/my_model@refs%2Fweirdo"),  # not a "special revision" -> encode
    ],
)
def test_unresolve_path(path: str, revision: Optional[str], expected_path: str, path_in_repo: str) -> None:
    fs = HfFileSystem()
    path = path + "/" + path_in_repo if path_in_repo else path
    expected_path = expected_path + "/" + path_in_repo if path_in_repo else expected_path

    with mock_repo_info(fs):
        assert fs.resolve_path(path, revision=revision).unresolve() == expected_path


@pytest.mark.parametrize("root_path", ["buckets/username/my_bucket", "hf://buckets/username/my_bucket"])
@pytest.mark.parametrize("path", ["", "file.txt", "path/to/file", "path/to/@not-a-revision.txt"])
def test_unresolve_bucket_path(root_path: str, path: str) -> None:
    fs = HfFileSystem()
    bucket_id = "username/my_bucket"
    expected_path = "buckets/" + bucket_id + "/" + path if path else "buckets/" + bucket_id
    path = root_path + "/" + path if path else root_path

    with mock_bucket_info(fs):
        assert fs.resolve_path(path).unresolve() == expected_path


def test_resolve_path_with_refs_revision() -> None:
    """
    Testing a very specific edge case where a user has a repo with a revisions named "refs" and a file/directory
    named "pr/10". We can still process them but the user has to use the `revision` argument to disambiguate between
    the two.
    """
    fs = HfFileSystem()
    with mock_repo_info(fs):
        resolved = fs.resolve_path("hf://username/my_model@refs/pr/10", revision="refs")
        assert isinstance(resolved, HfFileSystemResolvedRepositoryPath)
        assert resolved.revision == "refs"
        assert resolved.path_in_repo == "pr/10"
        assert resolved.unresolve() == "username/my_model@refs/pr/10"


def mock_repo_info(fs: HfFileSystem):
    def _inner(repo_id: str, *, revision: str, repo_type: str, **kwargs):
        if repo_id not in ["username/my_dataset", "username/my_model"]:
            raise RepositoryNotFoundError(repo_id, response=Mock())
        if revision is not None and revision not in ["main", "dev", "refs"] and not revision.startswith("refs/"):
            raise RevisionNotFoundError(revision, response=Mock())

    return patch.object(fs._api, "repo_info", _inner)


def mock_bucket_info(fs: HfFileSystem, bucket_ids: list[str] | None = None):
    allowed = bucket_ids if bucket_ids is not None else ["username/my_bucket"]

    def _inner(bucket_id: str, *_, **kwargs):
        if bucket_id not in allowed:
            raise BucketNotFoundError(bucket_id, response=Mock())

    return patch.object(fs._api, "bucket_info", _inner)


def test_resolve_path_with_non_matching_revisions():
    fs = HfFileSystem()
    with pytest.raises(ValueError):
        fs.resolve_path("username/my_model@dev", revision="main")


def test_stream_file_open_if_not_found():
    # Regression test: opening a missing file in streaming mode (block_size=0) must raise
    # FileNotFoundError like the buffered HfFileSystemFile, not an AttributeError.
    fs = HfFileSystem()
    with patch.object(fs, "resolve_path", side_effect=FileNotFoundError("missing/repo")):
        with pytest.raises(FileNotFoundError):
            HfFileSystemStreamFile(fs, "hf://missing/repo/not_existing_file.txt")


def test_repo_operations_in_transaction_not_supported():
    # Repo writes, deletes and copies must not create commits inside a transaction
    fs = HfFileSystem()
    with (
        mock_repo_info(fs),
        patch.object(fs._api, "upload_file") as mock_upload_file,
        patch.object(fs._api, "create_commit") as mock_create_commit,
        patch.object(fs._api, "delete_file") as mock_delete_file,
    ):
        with fs.transaction:
            for mode in ["w", "wb", "x", "xb"]:
                with pytest.raises(NotImplementedError):
                    fs.open("username/my_model/file.txt", mode)
            with pytest.raises(NotImplementedError):
                fs.cp_file("username/my_model/file.txt", "username/my_model/file_copy.txt")
            with pytest.raises(NotImplementedError):
                fs.rm_file("username/my_model/file.txt")
            with pytest.raises(NotImplementedError):
                fs.rm("username/my_model/file.txt")
    mock_upload_file.assert_not_called()
    mock_create_commit.assert_not_called()
    mock_delete_file.assert_not_called()


def test_bucket_file_left_open_in_transaction_is_uploaded():
    # A file still open when the transaction ends must be flushed before upload
    fs = HfFileSystem()
    uploaded = {}

    def _batch_bucket_files(bucket_id, add=None, **kwargs):
        for src, dst in add or []:
            with open(src, "rb") as f:
                uploaded[dst] = f.read()

    with mock_bucket_info(fs), patch.object(fs._api, "batch_bucket_files", side_effect=_batch_bucket_files):
        with fs.transaction:
            f = fs.open("hf://buckets/username/my_bucket/file.txt", "wb")
            f.write(b"hello")
    assert uploaded == {"file.txt": b"hello"}


def test_open_exclusive_create_existing_file_raises():
    fs = HfFileSystem()
    with (
        mock_repo_info(fs),
        patch.object(fs, "exists", return_value=True),
        patch.object(fs._api, "upload_file") as upload_mock,
    ):
        with pytest.raises(FileExistsError):
            fs.open("hf://datasets/username/my_dataset/file.txt", "xb")
        upload_mock.assert_not_called()


def test_open_exclusive_create_missing_file_uploads():
    fs = HfFileSystem()
    with (
        mock_repo_info(fs),
        patch.object(fs, "exists", return_value=False),
        patch.object(fs._api, "upload_file") as upload_mock,
    ):
        with fs.open("hf://datasets/username/my_dataset/file.txt", "xb") as f:
            f.write(b"first")
        upload_mock.assert_called_once()


@pytest.mark.parametrize("value", [b"hello", bytearray(b"hello"), memoryview(b"hXeXlXlXo")[::2]])
def test_pipe_file_and_write_bytes_no_tempfiles(value):
    fs = HfFileSystem(skip_instance_cache=True)
    fs.dircache["datasets/username/my_dataset@dev"] = []
    fs.dircache["buckets/username/my_bucket/dir"] = []
    with (
        mock_repo_info(fs),
        mock_bucket_info(fs),
        patch.object(tempfile, "NamedTemporaryFile", side_effect=AssertionError("unexpected tempfile")),
        patch.object(fs._api, "create_commit") as commit_mock,
        patch.object(fs._api, "batch_bucket_files") as batch_mock,
    ):
        fs.pipe_file(
            "hf://datasets/username/my_dataset/file.txt",
            value,
            revision="dev",
            commit_message="msg",
            commit_description="desc",
            create_pr=True,
            parent_commit="abc",
        )
        fs.pipe("hf://buckets/username/my_bucket/dir/file.txt", value)
        fs.write_bytes("hf://buckets/username/my_bucket/wb.txt", b"wb")

    commit_mock.assert_called_once()
    kw = commit_mock.call_args.kwargs
    assert (kw["repo_id"], kw["repo_type"], kw["revision"], kw["token"]) == (
        "username/my_dataset",
        "dataset",
        "dev",
        fs.token,
    )
    assert (kw["commit_message"], kw["commit_description"], kw["create_pr"], kw["parent_commit"]) == (
        "msg",
        "desc",
        True,
        "abc",
    )
    assert [(op.path_in_repo, op.path_or_fileobj) for op in kw["operations"]] == [("file.txt", b"hello")]
    assert batch_mock.call_args_list[0].args == ("username/my_bucket",)
    assert batch_mock.call_args_list[0].kwargs == {"add": [(b"hello", "dir/file.txt")]}
    assert batch_mock.call_args_list[1].kwargs == {"add": [(b"wb", "wb.txt")]}
    assert "datasets/username/my_dataset@dev" not in fs.dircache
    assert "buckets/username/my_bucket/dir" not in fs.dircache


def test_pipe_dict_batches_by_target_and_deduplicates_paths():
    fs = HfFileSystem(skip_instance_cache=True)
    fs.dircache["buckets/username/my_bucket/dir"] = []
    fs.dircache["datasets/username/my_dataset/dir"] = []
    paths = {
        "hf://buckets/username/my_bucket/dir/a.txt": b"old",
        "buckets/username/my_bucket/dir/a.txt": b"new",  # duplicate -> last write wins
        "hf://buckets/username/other_bucket/o.txt": b"o",
        "hf://datasets/username/my_dataset/dir/m1.txt": b"m1",
        "hf://datasets/username/my_dataset/dir/m2.txt": b"m2",
        "hf://datasets/username/my_dataset@dev/d1.txt": b"d1",
    }
    with (
        mock_repo_info(fs),
        mock_bucket_info(fs, ["username/my_bucket", "username/other_bucket"]),
        patch.object(tempfile, "NamedTemporaryFile", side_effect=AssertionError("unexpected tempfile")),
        patch.object(fs._api, "batch_bucket_files") as batch_mock,
        patch.object(fs._api, "create_commit") as commit_mock,
    ):
        fs.pipe(paths)

    assert [c.args[0] for c in batch_mock.call_args_list] == ["username/my_bucket", "username/other_bucket"]
    assert batch_mock.call_args_list[0].kwargs == {"add": [(b"new", "dir/a.txt")]}
    assert batch_mock.call_args_list[1].kwargs == {"add": [(b"o", "o.txt")]}

    commits = {c.kwargs["revision"]: c.kwargs for c in commit_mock.call_args_list}
    assert set(commits) == {"main", "dev"}
    assert commits["main"]["commit_message"] == "Upload 2 files with huggingface_hub"
    assert all(isinstance(op, CommitOperationAdd) for op in commits["main"]["operations"])
    assert [(op.path_in_repo, op.path_or_fileobj) for op in commits["main"]["operations"]] == [
        ("dir/m1.txt", b"m1"),
        ("dir/m2.txt", b"m2"),
    ]
    assert commits["dev"]["commit_message"] == "Upload d1.txt with huggingface_hub"
    assert [(op.path_in_repo, op.path_or_fileobj) for op in commits["dev"]["operations"]] == [("d1.txt", b"d1")]
    assert "buckets/username/my_bucket/dir" not in fs.dircache
    assert "datasets/username/my_dataset/dir" not in fs.dircache


def test_pipe_validation_kwargs_fallback_and_partial_error_invalidation():
    fs = HfFileSystem(skip_instance_cache=True)
    with (
        mock_repo_info(fs),
        mock_bucket_info(fs),
        patch.object(fs._api, "batch_bucket_files") as batch_mock,
        patch.object(fs._api, "create_commit") as commit_mock,
    ):
        assert fs.pipe({}) is None
        with pytest.raises(ValueError, match="path must be str or dict"):
            fs.pipe(["hf://buckets/username/my_bucket/a.txt"])
        with pytest.raises(ValueError, match="Unsupported mode"):
            fs.pipe_file("hf://buckets/username/my_bucket/a.txt", b"x", mode="append")
        for bad_value in ("/etc/passwd", Path("/etc/passwd"), None, 123):
            with pytest.raises(TypeError, match="bytes-like"):
                fs.pipe_file("hf://datasets/username/my_dataset/a.txt", bad_value)
            with pytest.raises(TypeError, match="bytes-like"):
                fs.pipe({"hf://buckets/username/my_bucket/a.txt": bad_value})
        for root in ("hf://buckets/username/my_bucket", "hf://datasets/username/my_dataset"):
            with pytest.raises(IsADirectoryError):
                fs.pipe_file(root, b"x")
        with pytest.raises(FileNotFoundError):
            fs.pipe(
                {
                    "hf://buckets/username/my_bucket/ok.txt": b"ok",
                    "hf://datasets/username/missing/bad.txt": b"bad",
                }
            )
    batch_mock.assert_not_called()
    commit_mock.assert_not_called()

    # Unhandled fsspec kwargs (e.g. compression) delegate to AbstractFileSystem
    with (
        patch.object(fsspec.AbstractFileSystem, "pipe_file") as super_pipe_file,
        patch.object(fsspec.AbstractFileSystem, "pipe") as super_pipe,
    ):
        fs.pipe_file("hf://buckets/username/my_bucket/a.gz", b"x", compression="gzip")
        fs.pipe({"hf://buckets/username/my_bucket/a.gz": b"x"}, compression="gzip")
    super_pipe_file.assert_called_once()
    super_pipe.assert_called_once()

    # Bucket batch failure still invalidates dircache (partial operations may have landed)
    fs.dircache["buckets/username/my_bucket/dir"] = []
    with (
        mock_bucket_info(fs),
        patch.object(fs._api, "batch_bucket_files", side_effect=RuntimeError("partial")),
    ):
        with pytest.raises(RuntimeError, match="partial"):
            fs.pipe_file("hf://buckets/username/my_bucket/dir/a.txt", b"x")
    assert "buckets/username/my_bucket/dir" not in fs.dircache


def test_pipe_create_mode_and_overwrite_skips_checks():
    fs = HfFileSystem(skip_instance_cache=True)
    # Duplicate alias (including leading "./") in create mode raises FileExistsError upfront
    with (
        mock_bucket_info(fs),
        mock_repo_info(fs),
        patch.object(fs._api, "batch_bucket_files") as batch_mock,
        patch.object(fs._api, "create_commit") as commit_mock,
    ):
        with pytest.raises(FileExistsError, match="Duplicate destination"):
            fs.pipe(
                {
                    "hf://buckets/username/my_bucket/a.txt": b"1",
                    "buckets/username/my_bucket/a.txt": b"2",
                },
                mode="create",
            )
        with pytest.raises(FileExistsError, match="Duplicate destination"):
            fs.pipe(
                {
                    "hf://datasets/username/my_dataset/a.txt": b"1",
                    "hf://datasets/username/my_dataset/./a.txt": b"2",
                },
                mode="create",
            )
    batch_mock.assert_not_called()
    commit_mock.assert_not_called()

    # Multi-target collision checked before any target uploads
    with (
        mock_repo_info(fs),
        mock_bucket_info(fs),
        patch.object(fs._api, "get_bucket_paths_info", return_value=[]) as bucket_info_mock,
        patch.object(fs._api, "get_paths_info", return_value=[Mock(path="exists.txt")]) as repo_info_mock,
        patch.object(fs._api, "batch_bucket_files") as batch_mock,
        patch.object(fs._api, "create_commit") as commit_mock,
    ):
        with pytest.raises(FileExistsError):
            fs.pipe(
                {
                    "hf://buckets/username/my_bucket/new.txt": b"b",
                    "hf://datasets/username/my_dataset/exists.txt": b"r",
                },
                mode="create",
            )
    bucket_info_mock.assert_called_once_with("username/my_bucket", ["new.txt"])
    repo_info_mock.assert_called_once_with("username/my_dataset", ["exists.txt"], revision="main", repo_type="dataset")
    batch_mock.assert_not_called()
    commit_mock.assert_not_called()

    # >1000 repo paths chunk get_paths_info; default mode="overwrite" makes zero existence checks
    with (
        mock_repo_info(fs),
        patch.object(fs._api, "get_paths_info", return_value=[]) as repo_info_mock,
        patch.object(fs._api, "create_commit") as commit_mock,
    ):
        fs.pipe({f"hf://datasets/username/my_dataset/f_{i}.txt": b"x" for i in range(1005)}, mode="create")
        assert repo_info_mock.call_count == 2
        repo_info_mock.reset_mock()
        fs.pipe_file("hf://datasets/username/my_dataset/ow.txt", b"x")
        repo_info_mock.assert_not_called()
        assert commit_mock.call_count == 2


def test_pipe_in_transaction():
    fs = HfFileSystem(skip_instance_cache=True)
    uploaded = {}

    def _batch_bucket_files(bucket_id, add=None, **kwargs):
        for src, dst in add or []:
            with open(src, "rb") as f:
                uploaded[dst] = f.read()

    with (
        mock_repo_info(fs),
        mock_bucket_info(fs),
        patch.object(fs._api, "batch_bucket_files", side_effect=_batch_bucket_files) as batch_mock,
        patch.object(fs._api, "create_commit") as commit_mock,
    ):
        with fs.transaction:
            with pytest.raises(NotImplementedError):
                fs.pipe_file("hf://datasets/username/my_dataset/a.txt", b"a")
            with pytest.raises(NotImplementedError):
                fs.pipe({"hf://datasets/username/my_dataset/a.txt": b"a"})
        commit_mock.assert_not_called()

        with fs.transaction:
            fs.pipe_file("hf://buckets/username/my_bucket/one.txt", b"1")
            fs.pipe({"hf://buckets/username/my_bucket/two.txt": b"2"})
            assert batch_mock.call_count == 0
        assert uploaded == {"one.txt": b"1", "two.txt": b"2"}

        uploaded.clear()
        batch_mock.reset_mock()
        with pytest.raises(RuntimeError):
            with fs.transaction:
                fs.pipe({"hf://buckets/username/my_bucket/three.txt": b"3"})
                raise RuntimeError("boom")
        batch_mock.assert_not_called()
        assert uploaded == {}


def test_put_file_and_put_recursive_batch_no_tempfiles(tmp_path):
    (tmp_path / "sub").mkdir()
    f1 = tmp_path / "a.txt"
    f2 = tmp_path / "sub" / "b.txt"
    f1.write_bytes(b"alpha")
    f2.write_bytes(b"beta")

    fs = HfFileSystem(skip_instance_cache=True)
    with (
        mock_repo_info(fs),
        mock_bucket_info(fs),
        patch.object(fs, "info", side_effect=FileNotFoundError),
        patch.object(tempfile, "NamedTemporaryFile", side_effect=AssertionError("unexpected tempfile")),
        patch.object(fs._api, "batch_bucket_files") as batch_mock,
        patch.object(fs._api, "create_commit") as commit_mock,
    ):
        fs.put_file(f1, "hf://buckets/username/my_bucket/single.txt")
        fs.put(str(tmp_path) + "/", "hf://buckets/username/my_bucket/dir", recursive=True)
        # 1-file dir + maxdepth=1 must preserve filename under dest dir (not collapse to dest file)
        fs.put(str(tmp_path), "hf://datasets/username/my_dataset/bounded", recursive=True, maxdepth=1)

    assert batch_mock.call_count == 2
    assert batch_mock.call_args_list[0].kwargs == {"add": [(str(f1), "single.txt")]}
    assert sorted(batch_mock.call_args_list[1].kwargs["add"]) == sorted(
        [(str(f1), "dir/a.txt"), (str(f2), "dir/sub/b.txt")]
    )

    commit_mock.assert_called_once()
    ops = commit_mock.call_args.kwargs["operations"]
    assert [(op.path_in_repo, op.path_or_fileobj) for op in ops] == [("bounded/a.txt", str(f1))]


def test_put_validation_callbacks_kwargs_and_transaction(tmp_path):
    f1 = tmp_path / "a.txt"
    f1.write_bytes(b"hello")
    fs = HfFileSystem(skip_instance_cache=True)

    with pytest.raises(ValueError, match="Mismatched path lengths"):
        fs.put([str(f1), str(f1)], ["hf://buckets/username/my_bucket/a.txt"])

    # Custom callback or unhandled kwargs (e.g. compression) delegate to AbstractFileSystem
    with (
        patch.object(fsspec.AbstractFileSystem, "put_file") as super_put_file,
        patch.object(fsspec.AbstractFileSystem, "put") as super_put,
        patch.object(fs._api, "batch_bucket_files") as batch_mock,
    ):
        fs.put_file(str(f1), "hf://buckets/username/my_bucket/a.txt", callback=fsspec.callbacks.Callback())
        fs.put_file(str(f1), "hf://buckets/username/my_bucket/a.gz", compression="gzip")
        fs.put(str(f1), "hf://buckets/username/my_bucket/a.gz", compression="gzip")
    assert super_put_file.call_count == 2
    super_put.assert_called_once()
    batch_mock.assert_not_called()

    # Inside a bucket transaction, put_file defers via open("wb")
    uploaded = {}

    def _batch(bucket_id, add=None, **kw):
        for src, dst in add or []:
            with open(src, "rb") as f:
                uploaded[dst] = f.read()

    with mock_bucket_info(fs), patch.object(fs._api, "batch_bucket_files", side_effect=_batch) as batch_mock:
        with fs.transaction:
            fs.put_file(str(f1), "hf://buckets/username/my_bucket/tx.txt")
            assert batch_mock.call_count == 0
    assert uploaded == {"tx.txt": b"hello"}


def test_get_batches_bucket_downloads_and_handles_fallbacks(tmp_path):
    fs = HfFileSystem(skip_instance_cache=True)
    remote = ["hf://buckets/username/my_bucket/a.txt", "hf://buckets/username/my_bucket/sub/b.txt"]
    local = [str(tmp_path / "a.txt"), str(tmp_path / "sub" / "b.txt")]

    # Batches multi-file bucket download into one download_bucket_files() call
    with (
        mock_bucket_info(fs),
        patch.object(hf_file_system, "is_xet_available", return_value=True),
        patch.object(fs, "isdir", return_value=False),
        patch.object(fs._api, "download_bucket_files") as dl_mock,
        patch.object(fs, "get_file") as get_file_mock,
    ):
        fs.get(remote, local)
    dl_mock.assert_called_once_with(
        "username/my_bucket",
        files=[("a.txt", local[0]), ("sub/b.txt", local[1])],
        raise_on_missing_files=True,
    )
    get_file_mock.assert_not_called()

    # Duplicate local destinations fall back to sequential get_file()
    dup_local = [str(tmp_path / "same.txt"), str(tmp_path / "same.txt")]
    with (
        mock_bucket_info(fs),
        patch.object(hf_file_system, "is_xet_available", return_value=True),
        patch.object(fs, "isdir", return_value=False),
        patch.object(fs._api, "download_bucket_files") as dl_mock,
        patch.object(fs, "get_file") as get_file_mock,
    ):
        fs.get(remote, dup_local)
    dl_mock.assert_not_called()
    assert get_file_mock.call_count == 2

    # Missing file translates EntryNotFoundError -> FileNotFoundError
    with (
        mock_bucket_info(fs),
        patch.object(hf_file_system, "is_xet_available", return_value=True),
        patch.object(fs, "isdir", return_value=False),
        patch.object(fs._api, "download_bucket_files", side_effect=hf_file_system.EntryNotFoundError("missing")),
    ):
        with pytest.raises(FileNotFoundError):
            fs.get(remote, local)

    # Mismatched two-list lengths raise ValueError upfront
    with pytest.raises(ValueError, match="Mismatched path lengths"):
        fs.get(remote, [local[0]])

    # Paired list get with revision= passes revision-qualified path to get_file()
    with (
        mock_repo_info(fs),
        patch.object(fs, "isdir", return_value=False),
        patch.object(fs, "get_file") as get_file_mock,
    ):
        fs.get(["hf://datasets/username/my_dataset/a.txt"], [local[0]], revision="dev")
    get_file_mock.assert_called_once()
    assert get_file_mock.call_args.args[0] == "datasets/username/my_dataset@dev/a.txt"

    # Custom callback, extra kwargs, or file-like dest list fall back to AbstractFileSystem.get
    with (
        patch.object(fsspec.AbstractFileSystem, "get") as super_get,
        patch.object(fs._api, "download_bucket_files") as dl_mock,
    ):
        fs.get(remote, local, callback=fsspec.callbacks.Callback())
        fs.get(remote, local, custom_kwarg=1)
        fs.get(remote, [io.BytesIO(), io.BytesIO()])
    assert super_get.call_count == 3
    dl_mock.assert_not_called()


def test_copy_and_mv_batch_operations():
    fs = HfFileSystem(skip_instance_cache=True)

    # 1. Bucket -> Xet V2 repo batched copy: 1 single create_commit([CommitOperationCopy, ...])
    with (
        mock_bucket_info(fs),
        mock_repo_info(fs),
        patch.object(fs, "info", return_value={"type": "file", "xet_hash": "a" * 64}),
        patch.object(fs._api, "create_commit") as commit_mock,
    ):
        fs.copy(
            ["hf://buckets/username/my_bucket/p0.parquet", "hf://buckets/username/my_bucket/p1.parquet"],
            ["hf://datasets/username/my_dataset/data/p0.parquet", "hf://datasets/username/my_dataset/data/p1.parquet"],
        )
    commit_mock.assert_called_once()
    ops = commit_mock.call_args.kwargs["operations"]
    assert [(op.src_repo_type, op.src_repo_id, op.src_path_in_repo, op.path_in_repo) for op in ops] == [
        ("bucket", "username/my_bucket", "p0.parquet", "data/p0.parquet"),
        ("bucket", "username/my_bucket", "p1.parquet", "data/p1.parquet"),
    ]

    # 2. Missing destination repo raises FileNotFoundError even under recursive=True / on_error="ignore"
    with (
        mock_bucket_info(fs),
        mock_repo_info(fs),
        patch.object(fs, "info", return_value={"type": "file", "xet_hash": "a" * 64}),
    ):
        with pytest.raises(FileNotFoundError):
            fs.copy(
                ["hf://buckets/username/my_bucket/a.txt"],
                ["hf://datasets/username/missing_repo/a.txt"],
                on_error="ignore",
            )

    # 3. Same-bucket mv: safe 2-step (batched copy, then literal delete ONLY after copy succeeds)
    with (
        mock_bucket_info(fs),
        patch.object(
            fs,
            "info",
            side_effect=lambda p, **kw: {"type": "file", "xet_hash": ("1" if p.endswith("a[1].txt") else "2") * 64},
        ),
        patch.object(fs, "expand_path", side_effect=AssertionError("must not re-glob literal mv paths")),
        patch.object(fs._api, "batch_bucket_files") as batch_mock,
    ):
        fs.mv(
            ["hf://buckets/username/my_bucket/old/a[1].txt", "hf://buckets/username/my_bucket/old/b.txt"],
            ["hf://buckets/username/my_bucket/new/a[1].txt", "hf://buckets/username/my_bucket/new/b.txt"],
        )
    assert batch_mock.call_count == 2
    assert batch_mock.call_args_list[0].kwargs == {
        "add": None,
        "copy": [
            ("bucket", "username/my_bucket", "1" * 64, "new/a[1].txt"),
            ("bucket", "username/my_bucket", "2" * 64, "new/b.txt"),
        ],
    }
    assert batch_mock.call_args_list[1].kwargs == {"delete": ["old/a[1].txt", "old/b.txt"]}

    # If copy fails in bucket mv, delete must NOT run
    with (
        mock_bucket_info(fs),
        patch.object(fs, "info", return_value={"type": "file", "xet_hash": "1" * 64}),
        patch.object(fs._api, "batch_bucket_files", side_effect=RuntimeError("copy failed")) as batch_mock,
    ):
        with pytest.raises(RuntimeError, match="copy failed"):
            fs.mv(["hf://buckets/username/my_bucket/old.txt"], ["hf://buckets/username/my_bucket/new.txt"])
    assert batch_mock.call_count == 1  # delete never attempted

    # 4. Same-repo mv: 1 atomic create_commit (including swap [a, b] -> [b, a])
    with (
        mock_repo_info(fs),
        patch.object(fs, "info", return_value={"type": "file"}),
        patch.object(fs._api, "create_commit") as commit_mock,
    ):
        fs.mv(
            ["hf://datasets/username/my_dataset/a.txt", "hf://datasets/username/my_dataset/b.txt"],
            ["hf://datasets/username/my_dataset/b.txt", "hf://datasets/username/my_dataset/a.txt"],
        )
    commit_mock.assert_called_once()
    ops = commit_mock.call_args.kwargs["operations"]
    assert [(type(op).__name__, op.path_in_repo) for op in ops] == [
        ("CommitOperationCopy", "b.txt"),
        ("CommitOperationCopy", "a.txt"),
    ]

    # 5. Non-atomic mv rejects create_pr, duplicate destinations, overlapping swaps, and repo tx
    with (
        mock_bucket_info(fs),
        mock_repo_info(fs),
        patch.object(fs, "info", return_value={"type": "file", "xet_hash": "1" * 64}),
        patch.object(fs._api, "batch_bucket_files") as batch_mock,
        patch.object(fs._api, "create_commit") as commit_mock,
    ):
        with pytest.raises(ValueError, match="create_pr"):
            fs.mv(
                ["hf://buckets/username/my_bucket/a.txt"],
                ["hf://datasets/username/my_dataset/a.txt"],
                create_pr=True,
            )
        with pytest.raises(ValueError, match="Overlapping"):
            fs.mv(
                ["hf://buckets/username/my_bucket/a.txt", "hf://buckets/username/my_bucket/b.txt"],
                ["hf://buckets/username/my_bucket/b.txt", "hf://buckets/username/my_bucket/a.txt"],
            )
        with pytest.raises(ValueError, match="Duplicate destinations"):
            fs.mv(
                ["hf://buckets/username/my_bucket/a.txt", "hf://buckets/username/my_bucket/b.txt"],
                ["hf://buckets/username/my_bucket/b.txt", "hf://buckets/username/my_bucket/b.txt"],
            )
        # Leading "./" repo alias is a clean no-op self-move (never copies onto itself then deletes!)
        fs.mv("hf://datasets/username/my_dataset/a.txt", "hf://datasets/username/my_dataset/./a.txt")
        with fs.transaction:
            with pytest.raises(NotImplementedError):
                fs.mv(["hf://datasets/username/my_dataset/a.txt"], ["hf://buckets/username/my_bucket/a.txt"])
    batch_mock.assert_not_called()
    commit_mock.assert_not_called()

    # Cross-repo copy forwards create_pr/parent_commit and scopes default commit message to dest
    with (
        mock_repo_info(fs),
        patch.object(fs, "info", return_value={"type": "file"}),
        patch.object(fs, "open", return_value=io.BytesIO(b"data")),
        patch.object(fs._api, "upload_file") as upload_mock,
    ):
        fs.copy(
            ["hf://username/my_model/secret_src.txt"],
            ["hf://datasets/username/my_dataset/dst.txt"],
            create_pr=True,
            parent_commit="abc",
        )
    upload_mock.assert_called_once()
    kw = upload_mock.call_args.kwargs
    assert kw["create_pr"] is True and kw["parent_commit"] == "abc"
    assert "secret_src" not in kw["commit_message"]

    # 6. Recursive directory self-move is a no-op; moving dir into own subdir raises ValueError
    with (
        mock_bucket_info(fs),
        patch.object(fs, "info", return_value={"type": "directory"}),
        patch.object(fs._api, "batch_bucket_files") as batch_mock,
    ):
        fs.mv("hf://buckets/username/my_bucket/dir", "buckets/username/my_bucket/dir", recursive=True)
        with pytest.raises(ValueError, match="own subdirectory"):
            fs.mv("hf://buckets/username/my_bucket/dir", "hf://buckets/username/my_bucket/dir/sub", recursive=True)
    batch_mock.assert_not_called()

    # 7. on_error="ignore" skips missing source; on_error="raise" raises FileNotFoundError
    def _info_one_missing(p, **kw):
        if p.endswith("missing.txt"):
            raise FileNotFoundError(p)
        return {"type": "file", "xet_hash": "a" * 64}

    with (
        mock_bucket_info(fs),
        patch.object(fs, "info", side_effect=_info_one_missing),
        patch.object(fs._api, "batch_bucket_files") as batch_mock,
    ):
        fs.copy(
            ["hf://buckets/username/my_bucket/ok.txt", "hf://buckets/username/my_bucket/missing.txt"],
            ["hf://buckets/username/my_bucket/dst_ok.txt", "hf://buckets/username/my_bucket/dst_missing.txt"],
            on_error="ignore",
        )
        batch_mock.assert_called_once_with(
            "username/my_bucket", add=None, copy=[("bucket", "username/my_bucket", "a" * 64, "dst_ok.txt")]
        )
        with pytest.raises(FileNotFoundError):
            fs.copy(
                ["hf://buckets/username/my_bucket/ok.txt", "hf://buckets/username/my_bucket/missing.txt"],
                ["hf://buckets/username/my_bucket/dst_ok.txt", "hf://buckets/username/my_bucket/dst_missing.txt"],
                on_error="raise",
            )


def test_rm_accepts_list_invalidates_subtree_and_scopes_commit_messages():
    fs = HfFileSystem(skip_instance_cache=True)
    fs.dircache["buckets/username/my_bucket/dir"] = []
    fs.dircache["buckets/username/my_bucket/dir/sub"] = [{"name": "buckets/username/my_bucket/dir/sub/f.txt"}]
    with (
        mock_bucket_info(fs),
        mock_repo_info(fs),
        patch.object(fs, "expand_path", side_effect=lambda p, **kw: p if isinstance(p, list) else [p]),
        patch.object(fs, "isdir", return_value=False),
        patch.object(fs._api, "batch_bucket_files") as batch_mock,
        patch.object(fs._api, "create_commit") as commit_mock,
    ):
        fs.rm(
            [
                "hf://buckets/username/my_bucket/dir",
                "hf://datasets/username/my_dataset/public_file.txt",
            ],
            recursive=True,
        )
    batch_mock.assert_called_once_with("username/my_bucket", delete=["dir"])
    commit_mock.assert_called_once()
    assert "my_bucket" not in commit_mock.call_args.kwargs["commit_message"]
    assert "buckets/username/my_bucket/dir" not in fs.dircache
    assert "buckets/username/my_bucket/dir/sub" not in fs.dircache


@pytest.mark.parametrize(
    ("not_supported_path", "expected_error"),
    [
        # empty path => not supported
        ("", NotImplementedError),
        # wrong repo_id => ValueError
        ("foo", ValueError),
        ("datasets", ValueError),
    ],
)
def test_access_repositories_lists(not_supported_path, expected_error: Type[Exception]):
    fs = HfFileSystem()
    with pytest.raises(expected_error):
        fs.info(not_supported_path)
    with pytest.raises(expected_error):
        fs.ls(not_supported_path)
    with pytest.raises(expected_error):
        fs.open(not_supported_path)


def test_exists_after_repo_creation(repo_factory: RepoFactory):
    """Regression test for #1945."""
    hffs = HfFileSystem(endpoint=ENDPOINT_STAGING, token=TOKEN, skip_instance_cache=True)
    repo_id = f"{USER}/{repo_name()}"
    assert not hffs.exists(repo_id)
    repo_factory(repo_id=repo_id)
    assert hffs.exists(repo_id, refresh=True)


def test_exists_after_repo_deletion(repo_factory: RepoFactory):
    """Test that exists() correctly reflects repository deletion."""
    # Initialize with staging endpoint and skip cache
    hffs = HfFileSystem(endpoint=ENDPOINT_STAGING, token=TOKEN, skip_instance_cache=True)
    api = hffs._api

    # Create a new repo
    repo_id = repo_factory().repo_id
    assert hffs.exists(repo_id, refresh=True)
    # Delete the repo
    api.delete_repo(repo_id=repo_id, repo_type="model")
    # Verify that the repo no longer exists.
    assert not hffs.exists(repo_id, refresh=True)


def _get_fs_token_and_dircache(fs):
    fs = HfFileSystem(endpoint=fs.endpoint, token=fs.token)
    return fs._fs_token, fs.dircache


def test_cache():
    HfFileSystem.clear_instance_cache()
    fs = HfFileSystem()
    fs.dircache = {"dummy": []}

    assert HfFileSystem() is fs
    assert HfFileSystem(endpoint=constants.ENDPOINT) is fs
    assert HfFileSystem(token=None, endpoint=constants.ENDPOINT) is fs

    another_fs = HfFileSystem(endpoint="something-else")
    assert another_fs is not fs
    assert another_fs.dircache != fs.dircache

    with multiprocessing.get_context("spawn").Pool() as pool:
        (fs_token, dircache), (_, another_dircache) = pool.map(_get_fs_token_and_dircache, [fs, another_fs])
        assert dircache == fs.dircache
        assert another_dircache != fs.dircache

    if os.name != "nt":  # "fork" is unavailable on windows
        with multiprocessing.get_context("fork").Pool() as pool:
            (fs_token, dircache), (_, another_dircache) = pool.map(_get_fs_token_and_dircache, [fs, another_fs])
            assert dircache == fs.dircache
            assert another_dircache != fs.dircache

    with multiprocessing.pool.ThreadPool() as pool:
        (fs_token, dircache), (_, another_dircache) = pool.map(_get_fs_token_and_dircache, [fs, another_fs])
        assert dircache == fs.dircache
        assert another_dircache != fs.dircache
        assert fs_token != fs._fs_token  # use a different instance for thread safety


@pytest.mark.production
def test_hf_file_system_file_can_handle_gzipped_file():
    """Test that HfFileSystemStreamFile.read() can handle gzipped files."""
    fs = HfFileSystem(endpoint=constants.ENDPOINT)
    # As of July 2025, the math_qa.py file is gzipped when queried from production:
    with fs.open("datasets/allenai/math_qa/math_qa.py", "r", encoding="utf-8") as f:
        out = f.read()
    assert "class MathQa" in out


@pytest.mark.production
def test_info_root_directory_last_commit_on_real_repo():
    fs = HfFileSystem(endpoint=constants.ENDPOINT)
    # Pinned revision so that new commits on the repo don't break the test
    revision = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
    path = f"openai-community/gpt2@{revision}"

    info = fs.info(path, expand_info=True)
    assert info["last_commit"].oid == revision
    assert info["last_commit"].title == "Adds the tokenizer configuration file (#80)"
    assert fs.modified(path) == datetime.datetime(2024, 2, 19, 10, 57, 45, tzinfo=datetime.timezone.utc)


_FAKE_REPO_ID = "fake/repo"
_FAKE_REPO = f"datasets/{_FAKE_REPO_ID}"
_FAKE_LAST_COMMIT = {"id": "oid", "title": "title", "date": "2025-01-01T00:00:00.000Z"}


def test_info_refresh_bypasses_parent_listing_cache():
    new_file = RepoFile(path="new.txt", size=3, oid="abc")
    with (
        patch.object(HfApi, "repo_info"),
        patch.object(HfApi, "list_repo_tree", return_value=[]),
        patch.object(HfApi, "get_paths_info", return_value=[new_file]) as get_paths_info,
    ):
        fs = HfFileSystem(skip_instance_cache=True)
        assert fs.ls("alice/demo", detail=False) == []

        with pytest.raises(FileNotFoundError):
            fs.info("alice/demo/new.txt")
        assert get_paths_info.call_count == 0

        assert fs.info("alice/demo/new.txt", refresh=True) == {
            "name": "alice/demo/new.txt",
            "size": 3,
            "type": "file",
        }
        assert get_paths_info.call_count == 1


class FakeTreeApi:
    """Mock of the parts of `HfApi` used by `HfFileSystem` to list the tree of a repository.

    It mimics the Hub `tree` endpoint:
    - at most 1000 entries (50 with `expand=True`) are returned per request,
    - pagination is cursor-based, i.e. pages can only be fetched one after the other,
    - a recursive listing returns all the folders and files below the requested path,
    - a non-recursive listing returns the direct children of the requested path.

    Entries are always returned "folders first, then files", each group sorted by path.
    """

    PAGE_SIZE = 1000
    EXPANDED_PAGE_SIZE = 50

    def __init__(self, files: dict[str, int], delay: float = 0.0, error_paths=()):
        self.files = dict(files)
        self.delay = delay
        self.error_paths = set(error_paths)
        self.calls = []  # one entry per request: (path in repo, recursive)
        self._lock = threading.Lock()
        self.in_flight = 0
        self.max_in_flight = 0

    def repo_info(self, repo_id, revision=None, repo_type=None, **kwargs):
        if repo_id != _FAKE_REPO_ID or revision not in (None, "main"):
            raise RepositoryNotFoundError(f"404 Client Error: Repository Not Found for repo: {repo_id}")
        return Mock(id=repo_id)

    def _entries(self, path: str | None, recursive: bool, expand: bool) -> list:
        prefix = path + "/" if path else ""
        files = sorted(path_in_repo for path_in_repo in self.files if path_in_repo.startswith(prefix))
        relatives = [path_in_repo[len(prefix) :] for path_in_repo in files]
        if recursive:
            # a recursive listing returns all the nested folders
            folders = {
                prefix + "/".join(relative.split("/")[:nb_parts])
                for relative in relatives
                for nb_parts in range(1, len(relative.split("/")))
            }
        else:
            # a non-recursive listing returns the direct children only
            folders = {prefix + relative.split("/")[0] for relative in relatives if "/" in relative}
            files = [path_in_repo for path_in_repo, relative in zip(files, relatives) if "/" not in relative]
        entries = [RepoFolder(path=folder, oid="oid") for folder in sorted(folders)]
        entries += [
            RepoFile(
                path=path_in_repo,
                size=self.files[path_in_repo],
                oid="oid",
                last_commit=_FAKE_LAST_COMMIT if expand else None,
            )
            for path_in_repo in files
        ]
        return entries

    def _paginate(self, path: str | None, recursive: bool, expand: bool):
        """Yield pages of entries, one request at a time (as the Hub `tree` endpoint does)."""
        if path in self.error_paths:
            raise RuntimeError(f"Failed to list {path}")
        entries = self._entries(path, recursive=recursive, expand=expand)
        page_size = self.EXPANDED_PAGE_SIZE if expand else self.PAGE_SIZE
        with self._lock:
            self.in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            for i in range(0, max(len(entries), 1), page_size):
                with self._lock:
                    self.calls.append((path, recursive))
                if self.delay:
                    time.sleep(self.delay)
                page = entries[i : i + page_size]
                yield page, i + page_size >= len(entries)
        finally:
            with self._lock:
                self.in_flight -= 1

    def _iter_repo_tree_pages(self, repo_id, path=None, recursive=True, expand=False, revision=None, repo_type=None):
        assert recursive  # only ever used to list a tree recursively
        yield from self._paginate(path, recursive=True, expand=expand)

    def list_repo_tree(self, repo_id, path=None, recursive=False, expand=False, revision=None, repo_type=None):
        for page, _ in self._paginate(path, recursive=recursive, expand=expand):
            yield from page


def _fake_fs(files: dict[str, int], max_workers: int, **fake_kwargs) -> tuple[HfFileSystem, FakeTreeApi]:
    api = FakeTreeApi(files, **fake_kwargs)
    fs = HfFileSystem(endpoint="https://fake.example.com", skip_instance_cache=True, max_workers=max_workers)
    fs._api = api
    return fs, api


def test_find_large_repo_is_listed_in_parallel():
    files = {f"dir_{i:03d}/file_{j:04d}.bin": 10 for i in range(20) for j in range(1100)}
    files["README.md"] = 5

    fs, api = _fake_fs(files, max_workers=16, delay=0.02)
    found = fs.find(_FAKE_REPO)

    assert api.max_in_flight > 1  # directories were listed concurrently
    # once the root pagination is known to be long, the root is listed one level deep and each of its
    # directories is listed by its own task: no task ever lists below a direct sub-directory
    assert all(path is None or "/" not in path for path, recursive in api.calls)
    assert {path for path, recursive in api.calls if path and recursive} == {f"dir_{i:03d}" for i in range(20)}
    # root pages until the split + 1 root listing + 2 pages per directory
    assert len(api.calls) <= 52

    # the same listing done sequentially (see `max_workers=1`) requires one request every 1000 entries
    sequential_fs, sequential_api = _fake_fs(files, max_workers=1, delay=0.02)
    assert sequential_fs.find(_FAKE_REPO) == found
    assert len(sequential_api.calls) == 23


def test_find_deeply_nested_repo_is_split_recursively():
    # 10 directories, each holding 10 sub-directories with 1100 files in them
    files = {f"dir_{i}/sub_{j}/file_{k:04d}.bin": 10 for i in range(10) for j in range(10) for k in range(1100)}

    fs, api = _fake_fs(files, max_workers=16)
    assert sorted(fs.find(_FAKE_REPO)) == sorted(f"{_FAKE_REPO}/{path}" for path in files)

    # each directory is listed on its own, one level deep
    assert {path for path, recursive in api.calls if path} == {f"dir_{i}" for i in range(10)} | {
        f"dir_{i}/sub_{j}" for i in range(10) for j in range(10)
    }
    assert all(path is None or path.count("/") <= 1 for path, recursive in api.calls)
    assert sorted(fs.dircache) == sorted(
        [_FAKE_REPO]
        + [f"{_FAKE_REPO}/dir_{i}" for i in range(10)]
        + [f"{_FAKE_REPO}/dir_{i}/sub_{j}" for i in range(10) for j in range(10)]
    )


def test_find_small_repo_is_listed_with_a_single_request():
    files = {"README.md": 3, "data/file.txt": 1, "data/sub/file2.txt": 2}

    fs, api = _fake_fs(files, max_workers=16)
    assert fs.find(_FAKE_REPO) == sorted(f"{_FAKE_REPO}/{path}" for path in files)
    assert api.calls == [(None, True)]  # a single page: nothing to split

    # the full tree is cached, directory by directory
    assert sorted(fs.dircache) == [_FAKE_REPO, f"{_FAKE_REPO}/data", f"{_FAKE_REPO}/data/sub"]
    assert [o["name"] for o in fs.dircache[f"{_FAKE_REPO}/data"]] == [
        f"{_FAKE_REPO}/data/sub",
        f"{_FAKE_REPO}/data/file.txt",
    ]

    # ... which can then be reused to list a sub-directory without any new request
    assert fs.ls(f"{_FAKE_REPO}/data/sub", detail=False) == [f"{_FAKE_REPO}/data/sub/file2.txt"]
    assert api.calls == [(None, True)]


def test_find_many_small_directories_is_not_split():
    # splitting a directory in (tiny) sub-directories would cost more requests than it would save
    files = {f"dir_{i:03d}/file_{j}.bin": 10 for i in range(400) for j in range(3)}

    fs, api = _fake_fs(files, max_workers=16)
    assert sorted(fs.find(_FAKE_REPO)) == sorted(f"{_FAKE_REPO}/{path}" for path in files)
    assert api.calls == [(None, True), (None, True)]  # 1600 entries listed through 2 pages


@pytest.mark.parametrize("maxdepth", [1, 2])
def test_find_maxdepth_does_not_list_deeper(maxdepth):
    files = {f"dir_{i:03d}/sub/file_{j:04d}.bin": 10 for i in range(20) for j in range(1100)}
    files["README.md"] = 5

    fs, api = _fake_fs(files, max_workers=16)
    found = fs.find(_FAKE_REPO, maxdepth=maxdepth, withdirs=True)
    expected = ["README.md"] + [f"dir_{i:03d}" for i in range(20)]
    if maxdepth >= 2:
        expected += [f"dir_{i:03d}/sub" for i in range(20)]
    # note: as per the fsspec spec, the root directory itself is part of the output
    assert sorted(found) == sorted([_FAKE_REPO] + [f"{_FAKE_REPO}/{path}" for path in expected])

    # nothing is listed below the requested depth
    assert all(path is None or path.count("/") < maxdepth for path, recursive in api.calls)
    assert all(not recursive for path, recursive in api.calls if path is not None)


def test_find_expand_info():
    files = {f"dir_{i}/file_{j}.bin": 10 for i in range(5) for j in range(60)}

    fs, api = _fake_fs(files, max_workers=16)
    found = fs.find(_FAKE_REPO, detail=True, expand_info=True)
    assert sorted(found) == sorted(f"{_FAKE_REPO}/{path}" for path in files)
    assert all(info["last_commit"] is not None for info in found.values())

    fs, api = _fake_fs(files, max_workers=16)
    found = fs.find(_FAKE_REPO, detail=True)
    assert all(info["last_commit"] is None for info in found.values())


def test_find_propagates_errors():
    files = {f"dir_{i:02d}/file_{j}.bin": 10 for i in range(10) for j in range(1100)}

    fs, api = _fake_fs(files, max_workers=4, error_paths=["dir_03"])
    with pytest.raises(RuntimeError):
        fs.find(_FAKE_REPO)
