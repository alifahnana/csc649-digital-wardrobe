"""Download ONLY the H&M files the experiments need (articles.csv + a few hundred images)
and build wardrobes in data/wardrobes/hm_01, hm_02, ...

Two sources:
  --source hf      (default) a Hugging Face copy of the H&M data (microsoft/hnm-search-data).
                   No account, no login, nothing to install.
  --source kaggle  the original Kaggle competition. Needs a verified Kaggle account that accepted the
                   rules, `pip install kaggle`, and an API token (Kaggle -> Settings -> API).

Usage:
  python scripts/download_hm_subset.py --n-wardrobes 20
  python scripts/download_hm_subset.py --source kaggle
  python scripts/download_hm_subset.py --articles C:\\path\\to\\articles.csv   # use a CSV you already have

One member runs it, then shares data/wardrobes with the others.

Safe to re-run: existing images are kept and only missing ones are downloaded.
Items are sampled without replacement across wardrobes (no image appears in two wardrobes).
"""
import argparse
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from wardrobe.config import DATA_DIR, HM_TYPE_TO_CATEGORY, SEED, WARDROBE_DIR  # noqa: E402
from wardrobe.preprocess import load_clean_image  # noqa: E402

COMP = "h-and-m-personalized-fashion-recommendations"
HF_BASE = "https://huggingface.co/datasets/microsoft/hnm-search-data/resolve/main/data/raw/"
AUTH_MARKERS = ("forbidden", "unauthorized", "rules", "credential", "kaggle.json", "authenticate",
                "could not find")
SOURCE = "hf"
_api = None


class AuthError(Exception):
    """The server refused access (login, token or terms problem), as opposed to a missing file."""


def hf_download(file_name: str, dest: Path) -> None:
    """Download one file from the public Hugging Face copy (plain HTTPS, with retries)."""
    out = dest / Path(file_name).name
    req = urllib.request.Request(HF_BASE + file_name, headers={"User-Agent": "csc649-wardrobe/1.0"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=60) as r, open(out, "wb") as f:
                shutil.copyfileobj(r, f)
            return
        except urllib.error.HTTPError as e:
            if e.code == 404:
                raise FileNotFoundError(f"not on server: {file_name}")
            if e.code in (401, 403):
                raise AuthError(f"HTTP {e.code} from server")
            if e.code in (429, 500, 502, 503, 504) and attempt < 3:
                time.sleep(2 ** (attempt + 1)); continue
            raise RuntimeError(f"HTTP {e.code}")
        except (urllib.error.URLError, TimeoutError) as e:
            if attempt < 3:
                time.sleep(2 ** (attempt + 1)); continue
            raise RuntimeError(f"network error: {e}")


def kaggle_download(file_name: str, dest: Path) -> None:
    """Download one competition file into dest (Python API; falls back to the kaggle CLI)."""
    global _api
    try:
        if _api is None:
            from kaggle.api.kaggle_api_extended import KaggleApi
            _api = KaggleApi()
            _api.authenticate()
        _api.competition_download_file(COMP, file_name, path=str(dest), quiet=True)
    except (ImportError, AttributeError, TypeError):
        code = "import sys; from kaggle.cli import main; sys.argv[0]='kaggle'; main()"
        r = subprocess.run([sys.executable, "-c", code, "competitions", "download", COMP,
                            "-f", file_name, "-p", str(dest), "-q"], capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError((r.stderr or r.stdout).strip()[-500:])


def fetch(file_name: str, out_path: Path) -> None:
    """Download one file to out_path, unzipping it if Kaggle delivered it zipped."""
    base = Path(file_name).name
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        (hf_download if SOURCE == "hf" else kaggle_download)(file_name, td)
        found = next((p for p in td.rglob("*") if p.is_file() and p.name in (base, base + ".zip")), None)
        if found is None:
            raise FileNotFoundError(f"Kaggle returned nothing for {file_name}")
        if found.name.endswith(".zip") and not base.endswith(".zip"):
            with zipfile.ZipFile(found) as z:
                z.extractall(td / "x")
            found = next((td / "x").rglob(base))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(found), str(out_path))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-wardrobes", type=int, default=20)
    ap.add_argument("--tops", type=int, default=8)
    ap.add_argument("--bottoms", type=int, default=6)
    ap.add_argument("--shoes", type=int, default=5)
    ap.add_argument("--articles", help="use this articles.csv instead of downloading it")
    ap.add_argument("--source", choices=["hf", "kaggle"], default="hf")
    a = ap.parse_args()
    global SOURCE
    SOURCE = a.source

    csv = Path(a.articles) if a.articles else DATA_DIR / "hm_raw" / "articles.csv"
    if not csv.exists():
        print("Downloading articles.csv ...")
        try:
            fetch("articles.csv", csv)
        except Exception as e:
            sys.exit(f"Could not download articles.csv: {e}\n"
                     "hf: check your internet connection. kaggle: check the token and accepted rules.")
    art = pd.read_csv(csv, dtype={"article_id": str})
    art["category"] = art["product_type_name"].map(HM_TYPE_TO_CATEGORY)
    art = art.dropna(subset=["category"])
    art["article_id"] = art["article_id"].str.zfill(10)
    print(art["category"].value_counts().to_string())

    used = {p.stem for p in WARDROBE_DIR.glob("hm_*/*/*.jpg")}      # resume support
    need = {"top": a.tops, "bottom": a.bottoms, "shoes": a.shoes}
    pools = {}
    for c, n in need.items():
        ids = art[(art.category == c) & ~art.article_id.isin(used)].sample(frac=1, random_state=SEED)
        if len(ids) < n * a.n_wardrobes:
            sys.exit(f"Not enough '{c}' articles ({len(ids)}). Check HM_TYPE_TO_CATEGORY in config.py.")
        pools[c] = list(ids.article_id)
    ptr = dict.fromkeys(need, 0)

    done = skipped = fails = 0
    for w in range(a.n_wardrobes):
        for c, n in need.items():
            dst = WARDROBE_DIR / f"hm_{w + 1:02d}" / c
            dst.mkdir(parents=True, exist_ok=True)
            got = len(list(dst.glob("*.jpg")))
            while got < n:
                if ptr[c] >= len(pools[c]):
                    sys.exit(f"Ran out of '{c}' articles with downloadable images.")
                aid = pools[c][ptr[c]]; ptr[c] += 1
                out = dst / f"{aid}.jpg"
                try:
                    fetch(f"images/{aid[:3]}/{aid}.jpg", out)
                    load_clean_image(out)                          # reject corrupt files
                    got += 1; done += 1; fails = 0
                    if done % 25 == 0:
                        print(f"  {done} images downloaded (wardrobe {w + 1}/{a.n_wardrobes})")
                except Exception as e:
                    out.unlink(missing_ok=True)
                    msg = str(e).replace(f"images/{aid[:3]}/{aid}.jpg", "").lower()
                    if isinstance(e, AuthError) or any(m in msg for m in AUTH_MARKERS):
                        sys.exit(f"The server refused the download: {e}\n"
                                 "Kaggle: check your API token and accepted rules. Otherwise try --source hf.")
                    if not isinstance(e, FileNotFoundError) and "not found" not in msg and "404" not in msg:
                        fails += 1
                        if fails >= 10:
                            sys.exit(f"Ten downloads failed in a row; last error: {e}")
                    else:
                        fails = 0
                    skipped += 1                                   # e.g. article has no image
    print(f"Done: {done} new images, {skipped} skipped. Wardrobes are in {WARDROBE_DIR}")


if __name__ == "__main__":
    main()