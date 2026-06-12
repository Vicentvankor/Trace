from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path


FILE_URLS = {
    "longmemeval_oracle.json": [
        "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_oracle.json",
        "https://raw.githubusercontent.com/getzep/graphiti/f5d27cb9d38619f7c9f5775b84bd1a7efee1f405/tests/evals/data/longmemeval_data/longmemeval_oracle.json",
    ],
    "longmemeval_s_cleaned.json": [
        "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_s_cleaned.json",
    ],
    "longmemeval_m_cleaned.json": [
        "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_m_cleaned.json",
    ],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", default="data/benchmarks/longmemeval")
    return parser.parse_args()


def download(url: str, out: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=300) as resp:
        out.write_bytes(resp.read())


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    downloaded = 0
    for fname, urls in FILE_URLS.items():
        target = output_dir / fname
        if target.exists() and target.stat().st_size > 0:
            print(f"[skip] {target} exists")
            downloaded += 1
            continue
        ok = False
        for url in urls:
            try:
                print(f"[downloading] {fname} <- {url}")
                download(url, target)
                print(f"[saved] {target} size={target.stat().st_size}")
                downloaded += 1
                ok = True
                break
            except Exception as e:
                print(f"[failed] {fname} from {url}: {e}")
        if not ok:
            print(f"[missing] {fname} (all sources failed)")
    print(f"[done] downloaded_or_existing={downloaded}/{len(FILE_URLS)}")


if __name__ == "__main__":
    main()
