"""下載 HaGRIDv2（512px 版）中數字 0 到 8 所需的類別與標註。

每類先取 --per-class 張，val 與 test 若不足 --min-eval 張再從官方切分補足。

用法：python -m hand_digits.data.download [--per-class 3000] [--min-eval 300]
"""
import argparse
import json
from pathlib import Path, PurePosixPath

from hand_digits.data.remote_zip import download_entries, list_entries
from hand_digits.gestures import HAGRID_CLASSES

BASE_URL = "https://rndml-team-cv.obs.ru-moscow-1.hc.sbercloud.ru/datasets/hagrid_v2"
IMAGES_URL = f"{BASE_URL}/hagridv2_512.zip"
ANNOTATIONS_URL = f"{BASE_URL}/annotations_with_landmarks/annotations.zip"
DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "hagrid"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def save_to(target_of):
    def save(entry, data):
        target = target_of(entry)
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + ".part")
        partial.write_bytes(data)
        partial.replace(target)

    return save


def download_missing(url, entries, target_of):
    missing = [entry for entry in entries if not target_of(entry).exists()]
    size = sum(entry.compress_size for entry in missing)
    print(f"需下載 {len(missing)} / {len(entries)} 個檔案，{size / 1e9:.2f} GB", flush=True)
    if missing:
        download_entries(url, missing, save_to(target_of))


def annotation_target(entry):
    path = PurePosixPath(entry.filename)
    return DATA_DIR / "annotations" / path.parent.name / path.name


def image_target(entry):
    path = PurePosixPath(entry.filename)
    return DATA_DIR / "images" / path.parent.name / path.name


def download_annotations():
    wanted = [
        entry
        for entry in list_entries(ANNOTATIONS_URL)
        if PurePosixPath(entry.filename).suffix == ".json"
        and PurePosixPath(entry.filename).stem in HAGRID_CLASSES
        and PurePosixPath(entry.filename).parent.name in {"train", "val", "test"}
    ]
    download_missing(ANNOTATIONS_URL, wanted, annotation_target)


def fill_evaluation(name, entries, selected_count, min_eval):
    """回傳要補抓的檔案，讓這個類別的 val 與 test 各至少有 min_eval 張。"""
    extra = []
    for split in ("val", "test"):
        annotations = json.loads(
            (DATA_DIR / "annotations" / split / f"{name}.json").read_text("utf-8")
        )
        members = [PurePosixPath(entry.filename).stem in annotations for entry in entries]
        shortage = max(0, min_eval - sum(members[:selected_count]))
        candidates = [e for e, m in zip(entries[selected_count:], members[selected_count:]) if m]
        extra += candidates[:shortage]
    return extra


def download_images(per_class, min_eval):
    by_class = {name: [] for name in HAGRID_CLASSES}
    for entry in list_entries(IMAGES_URL):
        path = PurePosixPath(entry.filename)
        if path.parent.name in by_class and path.suffix.lower() in IMAGE_SUFFIXES:
            by_class[path.parent.name].append(entry)
    # 檔名是隨機 UUID，取 zip 內相鄰的檔案等同隨機抽樣，又能合併成大區塊下載。
    selected = []
    for name, entries in by_class.items():
        if not entries:
            raise RuntimeError(f"壓縮檔內找不到類別 {name}")
        entries.sort(key=lambda e: e.header_offset)
        selected += entries[:per_class] + fill_evaluation(name, entries, per_class, min_eval)
    download_missing(IMAGES_URL, selected, image_target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-class", type=int, default=3000)
    parser.add_argument("--min-eval", type=int, default=300)
    arguments = parser.parse_args()
    download_annotations()
    download_images(arguments.per_class, arguments.min_eval)
    print("完成")
