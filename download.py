#!/usr/bin/env python3
"""
Download all Poly Haven Models > Furniture assets.

Poly Haven API notes:
- Use /assets?type=models&categories=furniture to list furniture model IDs.
- Use /files/{asset_id} to get download URLs.
- A unique User-Agent is required by Poly Haven's API terms.

Default output:
    assets/polyhaven/models/furniture/

Examples:
    python download.py
    python download.py --limit 3
    python download.py --quality 2k --format gltf
    python download.py --format blend --quality 1k
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests
from tqdm import tqdm


API_BASE = "https://api.polyhaven.com"
DEFAULT_USER_AGENT = "pj3-polyhaven-furniture-downloader/1.0 (academic research; local script)"


class PolyHavenFurnitureDownloader:
    def __init__(
        self,
        download_dir: Path,
        quality: str = "1k",
        file_format: str = "gltf",
        delay: float = 1.0,
        user_agent: str = DEFAULT_USER_AGENT,
        verify_md5: bool = True,
    ) -> None:
        self.download_dir = download_dir
        self.quality = quality
        self.file_format = file_format
        self.delay = delay
        self.verify_md5 = verify_md5
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": user_agent})
        self.download_dir.mkdir(parents=True, exist_ok=True)

    def list_furniture_models(self) -> list[str]:
        response = self.session.get(
            f"{API_BASE}/assets",
            params={"type": "models", "categories": "furniture"},
            timeout=30,
        )
        response.raise_for_status()
        data = response.json()
        if not isinstance(data, dict):
            raise ValueError(f"Unexpected /assets response type: {type(data).__name__}")
        return sorted(data.keys())

    def get_asset_info(self, asset_id: str) -> dict[str, Any]:
        response = self.session.get(f"{API_BASE}/info/{asset_id}", timeout=30)
        response.raise_for_status()
        return response.json()

    def get_asset_files(self, asset_id: str) -> dict[str, Any]:
        response = self.session.get(f"{API_BASE}/files/{asset_id}", timeout=30)
        response.raise_for_status()
        return response.json()

    def select_download(self, files: dict[str, Any]) -> dict[str, Any] | None:
        format_block = files.get(self.file_format)
        if not isinstance(format_block, dict):
            return None

        selected_quality = self.quality if self.quality in format_block else self._best_available_quality(format_block)
        if not selected_quality:
            return None

        quality_block = format_block[selected_quality]
        if not isinstance(quality_block, dict):
            return None

        extension = self._preferred_extension()
        if extension in quality_block:
            selected = quality_block[extension]
        else:
            selected = next(iter(quality_block.values()), None)

        if not isinstance(selected, dict) or "url" not in selected:
            return None

        files_to_download = [
            {
                "relative_path": self._filename_from_url(selected["url"]),
                "url": selected["url"],
                "size": selected.get("size"),
                "md5": selected.get("md5"),
            }
        ]
        include = selected.get("include")
        if isinstance(include, dict):
            for relative_path, include_file in include.items():
                if isinstance(include_file, dict) and "url" in include_file:
                    files_to_download.append(
                        {
                            "relative_path": relative_path,
                            "url": include_file["url"],
                            "size": include_file.get("size"),
                            "md5": include_file.get("md5"),
                        }
                    )

        return {
            "url": selected["url"],
            "size": selected.get("size"),
            "md5": selected.get("md5"),
            "quality": selected_quality,
            "format": self.file_format,
            "files": files_to_download,
        }

    def download_asset(self, asset_id: str) -> dict[str, Any]:
        time.sleep(self.delay)
        info = self.get_asset_info(asset_id)
        files = self.get_asset_files(asset_id)
        selected = self.select_download(files)
        if selected is None:
            return {"asset_id": asset_id, "status": "failed", "reason": "no matching downloadable model file"}

        asset_dir = self.download_dir / asset_id
        asset_dir.mkdir(parents=True, exist_ok=True)

        if self._is_existing_package_ok(asset_dir, selected):
            self._write_metadata(asset_dir, asset_id, info, selected, skipped=True)
            return {"asset_id": asset_id, "status": "skipped", "path": str(asset_dir)}

        for file_info in selected["files"]:
            target = asset_dir / file_info["relative_path"]
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists() and self._is_existing_file_ok(target, file_info):
                continue

            tmp_target = target.with_suffix(target.suffix + ".part")
            self._download_file(file_info["url"], tmp_target, file_info["relative_path"])
            tmp_target.replace(target)

            if self.verify_md5 and file_info.get("md5"):
                actual = self._md5(target)
                if actual.lower() != file_info["md5"].lower():
                    target.unlink(missing_ok=True)
                    return {
                        "asset_id": asset_id,
                        "status": "failed",
                        "reason": f"md5 mismatch for {file_info['relative_path']} expected={file_info['md5']} actual={actual}",
                    }

        self._write_metadata(asset_dir, asset_id, info, selected, skipped=False)
        return {"asset_id": asset_id, "status": "downloaded", "path": str(asset_dir)}

    def _download_file(self, url: str, tmp_target: Path, label: str) -> None:
        with self.session.get(url, stream=True, timeout=120) as response:
            response.raise_for_status()
            total = int(response.headers.get("content-length") or 0)
            with tmp_target.open("wb") as file:
                with tqdm(total=total, unit="B", unit_scale=True, desc=label) as progress:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            file.write(chunk)
                            progress.update(len(chunk))

    def _write_metadata(
        self,
        asset_dir: Path,
        asset_id: str,
        info: dict[str, Any],
        selected: dict[str, Any],
        skipped: bool,
    ) -> None:
        metadata = {
            "asset_id": asset_id,
            "name": info.get("name"),
            "categories": info.get("categories"),
            "tags": info.get("tags"),
            "authors": info.get("authors"),
            "description": info.get("description"),
            "polycount": info.get("polycount"),
            "dimensions": info.get("dimensions"),
            "license": "CC0",
            "source": f"https://polyhaven.com/a/{asset_id}",
            "download": selected,
            "local_files": [item["relative_path"] for item in selected["files"]],
            "skipped_existing_file": skipped,
        }
        (asset_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    def _is_existing_package_ok(self, asset_dir: Path, selected: dict[str, Any]) -> bool:
        for file_info in selected["files"]:
            target = asset_dir / file_info["relative_path"]
            if not target.exists() or not self._is_existing_file_ok(target, file_info):
                return False
        return True

    def _is_existing_file_ok(self, target: Path, selected: dict[str, Any]) -> bool:
        expected_size = selected.get("size")
        if expected_size and target.stat().st_size != int(expected_size):
            return False
        if self.verify_md5 and selected.get("md5"):
            return self._md5(target).lower() == selected["md5"].lower()
        return target.stat().st_size > 0

    def _filename_from_url(self, url: str) -> str:
        name = Path(urlparse(url).path).name
        return name or f"asset.{self._preferred_extension()}"

    def _preferred_extension(self) -> str:
        return {
            "gltf": "gltf",
            "blend": "blend",
            "fbx": "fbx",
            "usd": "usdz",
        }.get(self.file_format, self.file_format)

    @staticmethod
    def _best_available_quality(format_block: dict[str, Any]) -> str | None:
        for quality in ("1k", "2k", "4k", "8k"):
            if quality in format_block:
                return quality
        return next(iter(format_block.keys()), None)

    @staticmethod
    def _md5(path: Path) -> str:
        digest = hashlib.md5()
        with path.open("rb") as file:
            for chunk in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download Poly Haven furniture models.")
    parser.add_argument("--download-dir", default="assets/polyhaven/models/furniture", help="Output directory.")
    parser.add_argument("--quality", default="1k", choices=["1k", "2k", "4k", "8k"], help="Requested model texture resolution.")
    parser.add_argument("--format", default="gltf", choices=["gltf", "blend", "fbx", "usd"], help="Model package format.")
    parser.add_argument("--delay", type=float, default=1.0, help="Delay between assets, in seconds.")
    parser.add_argument("--limit", type=int, default=None, help="Download only the first N assets for testing.")
    parser.add_argument("--no-md5", action="store_true", help="Skip MD5 verification.")
    parser.add_argument("--user-agent", default=DEFAULT_USER_AGENT, help="Unique User-Agent required by Poly Haven API.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    downloader = PolyHavenFurnitureDownloader(
        download_dir=Path(args.download_dir),
        quality=args.quality,
        file_format=args.format,
        delay=args.delay,
        user_agent=args.user_agent,
        verify_md5=not args.no_md5,
    )

    asset_ids = downloader.list_furniture_models()
    if args.limit is not None:
        asset_ids = asset_ids[: args.limit]

    print(f"Found {len(asset_ids)} Poly Haven furniture model(s).")
    print(f"Downloading format={args.format}, quality={args.quality} into {Path(args.download_dir).resolve()}")

    results: list[dict[str, Any]] = []
    for index, asset_id in enumerate(asset_ids, start=1):
        print(f"\n[{index}/{len(asset_ids)}] {asset_id}")
        try:
            result = downloader.download_asset(asset_id)
        except Exception as exc:
            result = {"asset_id": asset_id, "status": "failed", "reason": str(exc)}
        results.append(result)
        print(f"  {result['status']}: {result.get('path') or result.get('reason', '')}")

    manifest_path = Path(args.download_dir) / "download_manifest.json"
    manifest = {
        "source": "https://polyhaven.com/models/furniture",
        "api": API_BASE,
        "format": args.format,
        "quality": args.quality,
        "count": len(results),
        "downloaded": sum(1 for item in results if item["status"] == "downloaded"),
        "skipped": sum(1 for item in results if item["status"] == "skipped"),
        "failed": [item for item in results if item["status"] == "failed"],
        "results": results,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("\nDone.")
    print(f"Manifest: {manifest_path}")
    if manifest["failed"]:
        print(f"Failed assets: {len(manifest['failed'])}")


if __name__ == "__main__":
    main()
