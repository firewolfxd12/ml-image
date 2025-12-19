import argparse
import random
import shutil
import urllib.parse
from io import BytesIO
from pathlib import Path
from typing import List, Dict, Set

import requests
from PIL import Image
from tqdm import tqdm
from torchvision import datasets

API_URL = "https://commons.wikimedia.org/w/api.php"


def _normalize_category(name: str) -> str:
    if name.startswith("Category:"):
        return name.split("Category:", 1)[1]
    return name


def _fetch_category_members(category: str, cmtype: str, session: requests.Session, limit: int | None = None) -> List[str]:
    titles: List[str] = []
    cont = None
    while True:
        params: Dict[str, str] = {
            "action": "query",
            "format": "json",
            "list": "categorymembers",
            "cmtitle": f"Category:{category}",
            "cmtype": cmtype,
            "cmlimit": "500",
        }
        if cont:
            params["cmcontinue"] = cont
        resp = session.get(API_URL, params=params, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        items = data.get("query", {}).get("categorymembers", [])
        for item in items:
            title = item.get("title")
            if title:
                titles.append(title)
        cont = data.get("continue", {}).get("cmcontinue")
        if not cont or (limit is not None and len(titles) >= limit):
            break
    if limit is None:
        return titles
    return titles[:limit]


def _search_titles(query: str, session: requests.Session, limit: int) -> List[str]:
    titles: List[str] = []
    offset = 0
    while len(titles) < limit:
        params = {
            "action": "query",
            "format": "json",
            "list": "search",
            "srsearch": query,
            "srnamespace": "6",
            "srlimit": "50",
            "sroffset": str(offset),
        }
        resp = session.get(API_URL, params=params, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        items = data.get("query", {}).get("search", [])
        for item in items:
            title = item.get("title")
            if title:
                titles.append(title)
        if not items:
            break
        offset += len(items)
    return titles[:limit]


def fetch_titles(category: str, limit: int, session: requests.Session, include_subcats: bool, max_subcats: int) -> List[str]:
    titles: List[str] = []
    seen: Set[str] = set()
    queue: List[str] = [category]
    subcats_seen = 0
    while queue and len(titles) < limit:
        current = queue.pop(0)
        for title in _fetch_category_members(current, "file", session):
            if title not in seen:
                seen.add(title)
                titles.append(title)
        if include_subcats and subcats_seen < max_subcats:
            subcats = _fetch_category_members(current, "subcat", session)
            for subcat in subcats:
                queue.append(_normalize_category(subcat))
                subcats_seen += 1
                if subcats_seen >= max_subcats:
                    break
    if len(titles) < limit:
        search_titles = _search_titles(category, session, limit - len(titles))
        for title in search_titles:
            if title not in seen:
                titles.append(title)
                seen.add(title)
    return titles[:limit]


def download_image(title: str, dest: Path, session: requests.Session, min_size: int) -> bool:
    url = "https://commons.wikimedia.org/wiki/Special:FilePath/" + urllib.parse.quote(title)
    resp = session.get(url, timeout=30)
    if resp.status_code != 200:
        return False
    if not resp.headers.get("content-type", "").startswith("image/"):
        return False
    try:
        img = Image.open(BytesIO(resp.content)).convert("RGB")
        if min(img.size) < min_size:
            return False
        dest.parent.mkdir(parents=True, exist_ok=True)
        img.save(dest, format="JPEG", quality=90)
        return True
    except Exception:
        return False


def download_class(category: str, out_dir: Path, limit: int, min_size: int, session: requests.Session, include_subcats: bool, max_subcats: int) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(out_dir.glob("*.jpg"))
    count = len(existing)
    if count >= limit:
        return count
    titles = fetch_titles(category, limit * 10, session, include_subcats, max_subcats)
    index = count
    for title in tqdm(titles, desc=f"download {category}", leave=False):
        if count >= limit:
            break
        dest = out_dir / f"{index:06d}.jpg"
        if download_image(title, dest, session, min_size):
            count += 1
            index += 1
    if count == 0:
        raise ValueError(f"No images found for category '{category}'. Try another category or enable subcategories.")
    return count


def split_class(raw_dir: Path, out_root: Path, class_name: str, train_frac: float, valid_frac: float, seed: int) -> None:
    files = sorted(raw_dir.glob("*.jpg"))
    if not files:
        raise ValueError(f"No images collected for class '{class_name}'.")
    rng = random.Random(seed)
    rng.shuffle(files)
    total = len(files)
    if total < 3:
        raise ValueError(f"Not enough images for class '{class_name}' to split into train/valid/test (found {total}).")
    train_count = int(total * train_frac)
    valid_count = int(total * valid_frac)
    test_count = total - train_count - valid_count
    if valid_count == 0:
        valid_count = 1
    if test_count == 0:
        test_count = 1
    train_count = total - valid_count - test_count
    if train_count <= 0:
        raise ValueError(f"Not enough images for class '{class_name}' after enforcing non-empty splits.")
    splits = {
        "train": files[:train_count],
        "valid": files[train_count:train_count + valid_count],
        "test": files[train_count + valid_count:],
    }
    for split, items in splits.items():
        if not items:
            raise ValueError(f"Empty split '{split}' for class '{class_name}'.")
        target_dir = out_root / split / class_name
        target_dir.mkdir(parents=True, exist_ok=True)
        for path in items:
            shutil.copy2(path, target_dir / path.name)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download images from Wikimedia Commons and build ImageFolder dataset")
    parser.add_argument("--raw-root", type=str, default="data/raw")
    parser.add_argument("--out-root", type=str, default="data/processed")
    parser.add_argument("--classes", nargs="+", default=["cats", "dogs"])
    parser.add_argument("--categories", nargs="+", default=["Cats", "Dogs"])
    parser.add_argument("--per-class", type=int, default=500)
    parser.add_argument("--train-fraction", type=float, default=0.8)
    parser.add_argument("--valid-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-size", type=int, default=128)
    parser.add_argument("--include-subcats", action="store_true")
    parser.add_argument("--max-subcats", type=int, default=200)
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args()

    if len(args.classes) != len(args.categories):
        raise ValueError("classes and categories must have the same length")

    raw_root = Path(args.raw_root)
    out_root = Path(args.out_root)
    if args.clean:
        if out_root.exists():
            shutil.rmtree(out_root)
        if raw_root.exists():
            shutil.rmtree(raw_root)

    session = requests.Session()
    session.headers.update({"User-Agent": "lab5-image-parser/1.0 (https://github.com/)"})
    downloaded = {}
    for class_name, category in zip(args.classes, args.categories):
        class_dir = raw_root / class_name
        count = download_class(category, class_dir, args.per_class, args.min_size, session, args.include_subcats, args.max_subcats)
        downloaded[class_name] = count

    for class_name in args.classes:
        split_class(raw_root / class_name, out_root, class_name, args.train_fraction, args.valid_fraction, args.seed)

    train_set = datasets.ImageFolder(out_root / "train")
    valid_set = datasets.ImageFolder(out_root / "valid")
    test_set = datasets.ImageFolder(out_root / "test")
    print("downloaded", downloaded)
    print("classes", train_set.classes)
    print("sizes", {"train": len(train_set), "valid": len(valid_set), "test": len(test_set)})


if __name__ == "__main__":
    main()
