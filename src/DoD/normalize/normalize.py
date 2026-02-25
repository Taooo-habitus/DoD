"""Document normalization into an image collection."""

from __future__ import annotations

import importlib
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Iterable, List

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tiff", ".bmp"}


def _progress(iterable, total: int | None, desc: str):
    try:
        from tqdm import tqdm
    except ImportError:
        return iterable
    return tqdm(iterable, total=total, desc=desc)


def _is_image(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_EXTENSIONS


def _sorted_image_paths(input_dir: Path) -> List[Path]:
    image_paths = sorted(p for p in input_dir.iterdir() if p.is_file() and _is_image(p))
    if not image_paths:
        raise ValueError(f"No images found in directory: {input_dir}")
    return image_paths


def normalize_to_images(
    input_path: Path,
    output_dir: Path,
    dpi: int = 200,
    image_format: str = "png",
    max_pages: int | None = None,
    pdf_thread_count: int = 4,
    pdf_render_batch_size: int = 32,
) -> List[Path]:
    """Normalize a document into a directory of images.

    Supported inputs:
    - PDF file (requires pdf2image)
    - Image file
    - Directory of images
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    if input_path.is_dir():
        return _copy_images(_sorted_image_paths(input_path), output_dir)

    if _is_image(input_path):
        return _copy_images([input_path], output_dir)

    if input_path.suffix.lower() == ".pdf":
        return _pdf_to_images(
            input_path,
            output_dir,
            dpi=dpi,
            image_format=image_format,
            max_pages=max_pages,
            pdf_thread_count=pdf_thread_count,
            pdf_render_batch_size=pdf_render_batch_size,
        )

    raise ValueError(f"Unsupported input type for normalization: {input_path}")


def _copy_images(image_paths: Iterable[Path], output_dir: Path) -> List[Path]:
    paths = list(image_paths)
    copied = []
    for idx, path in enumerate(
        _progress(paths, total=len(paths), desc="Normalize (copy images)"), start=1
    ):
        target = output_dir / f"page_{idx:04d}{path.suffix.lower()}"
        shutil.copy2(path, target)
        copied.append(target)
    return copied


def _pdf_to_images(
    pdf_path: Path,
    output_dir: Path,
    dpi: int,
    image_format: str,
    max_pages: int | None,
    pdf_thread_count: int,
    pdf_render_batch_size: int,
) -> List[Path]:
    try:
        pdf2image = importlib.import_module("pdf2image")
        convert_from_path = pdf2image.convert_from_path
        pdfinfo_from_path = pdf2image.pdfinfo_from_path
    except ImportError as exc:
        raise RuntimeError(
            "pdf2image is required for PDF normalization. Install it and ensure "
            "poppler is available on the system."
        ) from exc

    pdf_meta = pdfinfo_from_path(str(pdf_path))
    total_pages = int(pdf_meta.get("Pages", 0))
    if max_pages is not None:
        total_pages = min(total_pages, max(1, int(max_pages)))
    if total_pages <= 0:
        return []

    batch_size = max(1, int(pdf_render_batch_size))
    thread_count = max(1, int(pdf_thread_count))
    normalized_paths: List[Path] = []

    progress = None
    try:
        from tqdm import tqdm as tqdm_cls

        progress = tqdm_cls(total=total_pages, desc="Normalize (pdf to images)")
    except ImportError:
        progress = None
    try:
        for batch_start in range(1, total_pages + 1, batch_size):
            batch_end = min(batch_start + batch_size - 1, total_pages)
            pages = convert_from_path(
                str(pdf_path),
                dpi=dpi,
                first_page=batch_start,
                last_page=batch_end,
                thread_count=thread_count,
            )
            output_paths = [
                output_dir / f"page_{idx:04d}.{image_format.lower()}"
                for idx in range(batch_start, batch_end + 1)
            ]

            def _save_page(index: int) -> Path:
                target = output_paths[index]
                pages[index].save(target, image_format.upper())
                return target

            max_workers = min(thread_count, len(pages) or 1)
            saved_batch: List[Path] = [Path()] * len(pages)
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futures = {
                    pool.submit(_save_page, index): index for index in range(len(pages))
                }
                for future in as_completed(futures):
                    index = futures[future]
                    saved_batch[index] = future.result()
                    if progress is not None:
                        progress.update(1)
            if progress is None:
                for _ in saved_batch:
                    pass
            normalized_paths.extend(saved_batch)
    finally:
        if progress is not None:
            progress.close()

    return normalized_paths
