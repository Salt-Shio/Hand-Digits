"""用 HTTP Range 讀取遠端 zip，只下載需要的檔案。"""
import http.client
import io
import struct
import threading
import time
import urllib.parse
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor

LOCAL_HEADER_SIZE = 30
MAX_HEADER_BYTES = 4096  # 本地檔頭含檔名與 extra 欄位的寬鬆上限
RETRIES = 4


_local = threading.local()


def _connection(parts):
    """每個執行緒重複使用同一條連線，省去逐檔重新連線的時間。"""
    key = (parts.scheme, parts.netloc)
    if getattr(_local, "key", None) != key:
        kind = http.client.HTTPSConnection if parts.scheme == "https" else http.client.HTTPConnection
        _local.key, _local.connection = key, kind(parts.netloc, timeout=60)
    return _local.connection


def fetch_range(url, start, end):
    """下載 [start, end) 的位元組，失敗時重新連線再試。"""
    parts = urllib.parse.urlsplit(url)
    for attempt in range(RETRIES):
        connection = _connection(parts)
        try:
            connection.request("GET", parts.path, headers={"Range": f"bytes={start}-{end - 1}"})
            response = connection.getresponse()
            if response.status != 206:
                raise OSError(f"無法取得檔案片段，狀態碼 {response.status}")
            data = response.read()
            if len(data) != end - start:
                raise OSError(f"下載不完整：{len(data)} / {end - start}")
            return data
        except (OSError, http.client.HTTPException):
            connection.close()  # 下次 request 會自動重新連線
            if attempt == RETRIES - 1:
                raise
            time.sleep(2**attempt)


class RemoteFile(io.RawIOBase):
    """讓 zipfile 能讀取遠端檔案的目錄。"""

    def __init__(self, url):
        self.url = url
        self.position = 0
        request = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(request, timeout=60) as response:
            self.size = int(response.headers["Content-Length"])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}[whence]
        self.position = base + offset
        return self.position

    def readinto(self, buffer):
        end = min(self.position + len(buffer), self.size)
        if end <= self.position:
            return 0
        data = fetch_range(self.url, self.position, end)
        buffer[: len(data)] = data
        self.position = end
        return len(data)


def list_entries(url):
    """回傳 zip 內所有檔案的 ZipInfo。"""
    with zipfile.ZipFile(io.BufferedReader(RemoteFile(url), 1 << 20)) as archive:
        return [entry for entry in archive.infolist() if not entry.is_dir()]


def _extract(block, block_start, entry):
    offset = entry.header_offset - block_start
    name_length, extra_length = struct.unpack("<HH", block[offset + 26 : offset + 30])
    start = offset + LOCAL_HEADER_SIZE + name_length + extra_length
    data = block[start : start + entry.compress_size]
    if entry.compress_type == zipfile.ZIP_DEFLATED:
        data = zlib.decompress(data, -15)
    elif entry.compress_type != zipfile.ZIP_STORED:
        raise ValueError(f"不支援的壓縮格式：{entry.filename}")
    if zlib.crc32(data) != entry.CRC:
        raise ValueError(f"CRC 不符：{entry.filename}")
    return data


def download_entries(url, entries, save, block_bytes=16 << 20, workers=12):
    """把相鄰的檔案併成大區塊下載，每個檔案解出後呼叫 save(entry, data)。"""
    archive_size = RemoteFile(url).size
    blocks = []
    for entry in sorted(entries, key=lambda e: e.header_offset):
        end = min(entry.header_offset + entry.compress_size + MAX_HEADER_BYTES, archive_size)
        if blocks and entry.header_offset <= blocks[-1][1] and end - blocks[-1][0] <= block_bytes:
            blocks[-1][1] = end
            blocks[-1][2].append(entry)
        else:
            blocks.append([entry.header_offset, end, [entry]])

    def process(block):
        start, end, members = block
        data = fetch_range(url, start, end)
        for entry in members:
            save(entry, _extract(data, start, entry))

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(process, blocks))
