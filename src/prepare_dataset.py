import argparse
import random
import shutil
import threading
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import requests
from PIL import Image
from tqdm import tqdm
from torchvision import datasets

API_URL = "https://commons.wikimedia.org/w/api.php"
_thread_local = threading.local()


def get_session(user_agent: str) -> requests.Session:
    s = getattr(_thread_local, "session", None)
    if s is None:
        s = requests.Session()
        s.headers.update({"User-Agent": user_agent})
        _thread_local.session = s
    return s


def _normalize_category(name: str) -> str:
    if name.startswith("Category:"):
        return name.split("Category:", 1)[1]
    return name


def _get_json(
    session: requests.Session,
    url: str,
    params: Dict[str, str],
    timeout: int,
    retries: int,
    backoff: float,
) -> Dict:
    last_exc: Optional[Exception] = None
    for attempt in range(retries + 1):
        try:
            resp = session.get(url, params=params, timeout=timeout)
            if resp.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError(f"HTTP {resp.status_code}", response=resp)
            resp.raise_for_status()
            return resp.json()
        except Exception as e:
            last_exc = e
            if attempt < retries:
                time.sleep(backoff * (2**attempt))
            else:
                break
    raise last_exc


def _fetch_category_members(
    category: str,
    cmtype: str,
    session: requests.Session,
    *,
    limit: Optional[int],
    timeout: int,
    retries: int,
    backoff: float,
) -> List[str]:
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
        data = _get_json(session, API_URL, params, timeout=timeout, retries=retries, backoff=backoff)
        items = data.get("query", {}).get("categorymembers", [])
        for item in items:
            t = item.get("title")
            if t:
                titles.append(t)
                if limit is not None and len(titles) >= limit:
                    return titles[:limit]
        cont = data.get("continue", {}).get("cmcontinue")
        if not cont:
            break
    return titles if limit is None else titles[:limit]


def _search_titles(
    query: str,
    session: requests.Session,
    limit: int,
    *,
    timeout: int,
    retries: int,
    backoff: float,
) -> List[str]:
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
        data = _get_json(session, API_URL, params, timeout=timeout, retries=retries, backoff=backoff)
        items = data.get("query", {}).get("search", [])
        for item in items:
            t = item.get("title")
            if t:
                titles.append(t)
                if len(titles) >= limit:
                    return titles[:limit]
        if not items:
            break
        offset += len(items)
    return titles[:limit]


def fetch_titles(
    category: str,
    limit: int,
    session: requests.Session,
    include_subcats: bool,
    max_subcats: int,
    *,
    timeout: int,
    retries: int,
    backoff: float,
) -> List[str]:
    titles: List[str] = []
    seen: Set[str] = set()
    queue: List[str] = [category]
    subcats_seen = 0

    while queue and len(titles) < limit:
        current = queue.pop(0)

        for t in _fetch_category_members(
            current,
            "file",
            session,
            limit=None,
            timeout=timeout,
            retries=retries,
            backoff=backoff,
        ):
            if t not in seen:
                seen.add(t)
                titles.append(t)
                if len(titles) >= limit:
                    break

        if include_subcats and subcats_seen < max_subcats and len(titles) < limit:
            subcats = _fetch_category_members(
                current,
                "subcat",
                limit=None,
                session=session,
                timeout=timeout,
                retries=retries,
                backoff=backoff,
            )
            for sc in subcats:
                queue.append(_normalize_category(sc))
                subcats_seen += 1
                if subcats_seen >= max_subcats:
                    break

    if len(titles) < limit:
        extra = _search_titles(
            category,
            session,
            limit - len(titles),
            timeout=timeout,
            retries=retries,
            backoff=backoff,
        )
        for t in extra:
            if t not in seen:
                seen.add(t)
                titles.append(t)

    return titles[:limit]


def _download_bytes(
    url: str,
    session: requests.Session,
    timeout: int,
    retries: int,
    backoff: float,
) -> Optional[bytes]:
    for attempt in range(retries + 1):
        try:
            resp = session.get(url, timeout=timeout)
            if resp.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError(f"HTTP {resp.status_code}", response=resp)
            if resp.status_code != 200:
                return None
            ctype = resp.headers.get("content-type", "")
            if not ctype.startswith("image/"):
                return None
            return resp.content
        except Exception:
            if attempt < retries:
                time.sleep(backoff * (2**attempt))
            else:
                return None
    return None


def download_image(
    title: str,
    dest: Path,
    min_size: int,
    *,
    user_agent: str,
    thumb_width: int,
    timeout: int,
    retries: int,
    backoff: float,
    jpeg_quality: int,
) -> bool:
    session = get_session(user_agent)
    base = "https://commons.wikimedia.org/wiki/Special:FilePath/"
    url = base + urllib.parse.quote(title)
    if thumb_width and thumb_width > 0:
        url += f"?width={thumb_width}"

    content = _download_bytes(url, session, timeout=timeout, retries=retries, backoff=backoff)
    if content is None:
        return False

    try:
        img = Image.open(BytesIO(content)).convert("RGB")
        if min(img.size) < min_size:
            return False
        dest.parent.mkdir(parents=True, exist_ok=True)
        img.save(dest, format="JPEG", quality=jpeg_quality, optimize=False)
        return True
    except Exception:
        return False


def _clamp_dir_to_limit(out_dir: Path, limit: int) -> int:
    files = sorted(out_dir.glob("*.jpg"))
    if len(files) > limit:
        for p in files[limit:]:
            try:
                p.unlink()
            except Exception:
                pass
    return min(len(sorted(out_dir.glob("*.jpg"))), limit)


def download_class(
    category: str,
    out_dir: Path,
    limit: int,
    min_size: int,
    *,
    user_agent: str,
    include_subcats: bool,
    max_subcats: int,
    workers: int,
    thumb_width: int,
    attempts_factor: int,
    timeout: int,
    retries: int,
    backoff: float,
    jpeg_quality: int,
) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    existing_count = _clamp_dir_to_limit(out_dir, limit)
    if existing_count >= limit:
        return limit

    meta_session = requests.Session()
    meta_session.headers.update({"User-Agent": user_agent})

    needed = limit - existing_count
    titles = fetch_titles(
        category,
        limit=limit * max(2, attempts_factor),
        session=meta_session,
        include_subcats=include_subcats,
        max_subcats=max_subcats,
        timeout=timeout,
        retries=retries,
        backoff=backoff,
    )
    if not titles:
        raise ValueError(f"No titles found for category '{category}'.")

    start_idx = existing_count
    max_attempts = min(len(titles), needed * max(2, attempts_factor))
    jobs: List[Tuple[int, str]] = [(start_idx + i, titles[i]) for i in range(max_attempts)]

    success = 0
    success_lock = threading.Lock()
    stop = threading.Event()
    workers = max(1, min(workers, 64))

    def job(i: int, title: str) -> bool:
        if stop.is_set():
            return False
        dest = out_dir / f"{i:06d}.jpg"
        if dest.exists():
            return False
        ok = download_image(
            title,
            dest,
            min_size,
            user_agent=user_agent,
            thumb_width=thumb_width,
            timeout=timeout,
            retries=retries,
            backoff=backoff,
            jpeg_quality=jpeg_quality,
        )
        if ok:
            with success_lock:
                nonlocal success
                success += 1
                if success >= needed:
                    stop.set()
        return ok

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(job, i, t) for i, t in jobs]
        for _ in tqdm(as_completed(futures), total=len(futures), desc=f"download {category}", leave=False):
            if stop.is_set():
                break

    final_count = _clamp_dir_to_limit(out_dir, limit)
    if final_count < limit:
        raise ValueError(
            f"Could not reach {limit} images for category '{category}' (got {final_count}). "
            f"Try increasing --max-subcats or lowering --min-size or using a broader category."
        )
    return limit


def split_class(raw_dir: Path, out_root: Path, class_name: str, train_frac: float, valid_frac: float, seed: int) -> None:
    files = sorted(raw_dir.glob("*.jpg"))
    if not files:
        raise ValueError(f"No images collected for class '{class_name}'.")
    rng = random.Random(seed)
    rng.shuffle(files)

    total = len(files)
    train_count = int(total * train_frac)
    valid_count = int(total * valid_frac)
    test_count = total - train_count - valid_count

    if valid_count <= 0:
        valid_count = 1
    if test_count <= 0:
        test_count = 1
    train_count = total - valid_count - test_count
    if train_count <= 0:
        raise ValueError(f"Not enough images for class '{class_name}' after enforcing non-empty splits.")

    splits = {
        "train": files[:train_count],
        "valid": files[train_count : train_count + valid_count],
        "test": files[train_count + valid_count :],
    }

    for split, items in splits.items():
        target_dir = out_root / split / class_name
        target_dir.mkdir(parents=True, exist_ok=True)
        for p in items:
            shutil.copy2(p, target_dir / p.name)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fast Commons downloader with hard per-class cap")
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
    parser.add_argument("--max-subcats", type=int, default=50)
    parser.add_argument("--clean", action="store_true")
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--thumb-width", type=int, default=512)
    parser.add_argument("--attempts-factor", type=int, default=4)
    parser.add_argument("--timeout", type=int, default=30)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--backoff", type=float, default=0.5)
    parser.add_argument("--jpeg-quality", type=int, default=85)
    parser.add_argument("--user-agent", type=str, default="lab5-image-parser/fast-cap/1.0 (https://github.com/)")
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

    downloaded: Dict[str, int] = {}
    for class_name, category in zip(args.classes, args.categories):
        class_dir = raw_root / class_name
        count = download_class(
            category=category,
            out_dir=class_dir,
            limit=args.per_class,
            min_size=args.min_size,
            user_agent=args.user_agent,
            include_subcats=args.include_subcats,
            max_subcats=args.max_subcats,
            workers=args.workers,
            thumb_width=args.thumb_width,
            attempts_factor=args.attempts_factor,
            timeout=args.timeout,
            retries=args.retries,
            backoff=args.backoff,
            jpeg_quality=args.jpeg_quality,
        )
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
