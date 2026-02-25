#!/usr/bin/env python3
"""Adversarial transformations to evade AI detection."""

import asyncio
import io
import random

import aioboto3
import boto3
import numpy as np
from PIL import Image, ImageFilter

import config
import storage


# Version presets
VERSIONS = {
    "v4": {
        "blur_radius": 0.5,
        "jpeg_quality": 50,
        "film_grain_intensity": 0.02,
        "gaussian_noise_intensity": 10.0,
        "resize_factor": 0.5,
        "rotation_degrees": 1.0,
    },
    "v7": {
        "blur_radius": 0.5,
        "jpeg_quality": 70,
        "film_grain_intensity": 0.02,
        "gaussian_noise_intensity": 7.0,
        "resize_factor": 0.6,
        "rotation_degrees": 1.0,
    },
}

DEFAULT_VERSION = "v7"


def get_version_params(version: str = None) -> dict:
    """Get parameters for a specific version."""
    version = version or DEFAULT_VERSION
    if version not in VERSIONS:
        raise ValueError(
            f"Unknown version: {version}. Available: {list(VERSIONS.keys())}"
        )
    return VERSIONS[version].copy()


def adversarial_transform(
    gen_img: Image.Image,
    blur_radius: float = 0.5,
    jpeg_quality: int = 70,
    film_grain_intensity: float = 0.02,
    gaussian_noise_intensity: float = 7.0,
    resize_factor: float = 0.6,
    rotation_degrees: float = 1.0,
    seed: int = None,
) -> Image.Image:
    """Apply adversarial perturbations

    Args:
        gen_img: AI-generated image to transform
        blur_radius: Gaussian blur radius
        jpeg_quality: JPEG compression quality
        film_grain_intensity: Film grain intensity
        gaussian_noise_intensity: Gaussian noise intensity
        resize_factor: Downscale factor
        rotation_degrees: Rotation angle in degrees (1.0 default)
        seed: Random seed for reproducibility

    Returns:
        Transformed image
    """
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    def apply_gaussian_noise(image: Image.Image) -> Image.Image:
        """Apply gaussian noise to image."""
        if gaussian_noise_intensity <= 0:
            return image
        img_array = np.array(image).astype(np.float32)
        noise = np.random.randn(*img_array.shape) * gaussian_noise_intensity
        return Image.fromarray(np.clip(img_array + noise, 0, 255).astype(np.uint8))

    def apply_rotation_crop(image: Image.Image, degrees: float) -> Image.Image:
        """Rotate image and crop to avoid black bars."""
        if degrees == 0:
            return image
        import math

        w, h = image.size
        angle_rad = abs(math.radians(degrees))
        cos_a = math.cos(angle_rad)
        sin_a = math.sin(angle_rad)

        rotated = image.rotate(-degrees, resample=Image.BICUBIC, expand=True)
        rw, rh = rotated.size

        aspect = max(w, h) / min(w, h)
        scale = cos_a / (1 + sin_a * (aspect - 1) / aspect)

        scale *= 0.97

        crop_w = int(w * scale)
        crop_h = int(h * scale)

        # Center crop from rotated image
        left = (rw - crop_w) // 2
        top = (rh - crop_h) // 2
        cropped = rotated.crop((left, top, left + crop_w, top + crop_h))

        # Resize back to original dimensions
        return cropped.resize((w, h), Image.LANCZOS)

    img = gen_img.convert("RGB")
    original_size = img.size
    w, h = img.size

    # 0a. Rotate
    if rotation_degrees != 0:
        img = apply_rotation_crop(img, rotation_degrees)

    # 0b. Resize down
    if resize_factor < 1.0:
        new_w, new_h = int(w * resize_factor), int(h * resize_factor)
        img = img.resize((new_w, new_h), Image.LANCZOS)
        w, h = img.size

    # 0c. Apply noise
    img = apply_gaussian_noise(img)

    # 1. Light Gaussian blur
    if blur_radius > 0:
        img = img.filter(ImageFilter.GaussianBlur(radius=blur_radius))

    # 2. Film grain
    if film_grain_intensity > 0:
        img_array = np.array(img).astype(np.float32)
        grain = np.random.normal(0, film_grain_intensity * 255, (h, w))
        # Apply grain more to midtones (like real film)
        luminance = (
            0.299 * img_array[:, :, 0]
            + 0.587 * img_array[:, :, 1]
            + 0.114 * img_array[:, :, 2]
        )
        midtone_mask = 1.0 - np.abs(luminance - 128) / 128
        grain_scaled = grain * midtone_mask
        grain_rgb = np.stack([grain_scaled] * 3, axis=2)
        img_array = np.clip(img_array + grain_rgb, 0, 255).astype(np.uint8)
        img = Image.fromarray(img_array)

    # 3. JPEG compression
    jpeg_buffer = io.BytesIO()
    img.save(jpeg_buffer, format="JPEG", quality=jpeg_quality, subsampling=2)
    jpeg_buffer.seek(0)
    img = Image.open(jpeg_buffer).copy()

    # 4. Resize back to original size
    if resize_factor < 1.0:
        img = img.resize(original_size, Image.LANCZOS)

    return img


def process_single(
    gen_s3_path: str, output_path: str = None, seed: int = 42, version: str = None
):
    """Process a single image from S3."""
    s3_client = boto3.client("s3", region_name=config.S3_REGION)

    gen_key = gen_s3_path.replace(f"s3://{config.S3_BUCKET}/", "")
    print(f"Downloading: {gen_key}")
    response = s3_client.get_object(Bucket=config.S3_BUCKET, Key=gen_key)
    gen_img = Image.open(io.BytesIO(response["Body"].read()))

    params = get_version_params(version)
    params["seed"] = seed

    print(f"Applying adversarial transform ({version or DEFAULT_VERSION})...")
    result = adversarial_transform(gen_img, **params)

    if output_path:
        result.save(output_path, quality=95)
        print(f"Saved to {output_path}")

    return result


async def process_single_async(
    session,
    img: dict,
    output_generator: str,
    output_model: str,
    dry_run: bool,
    semaphore: asyncio.Semaphore,
    version: str = None,
) -> bool:
    """Process a single image asynchronously."""
    params = get_version_params(version)
    params["seed"] = 42

    async with semaphore:
        try:
            async with session.client("s3", region_name=config.S3_REGION) as s3_client:
                gen_key = img["gen_path"].replace(f"s3://{config.S3_BUCKET}/", "")
                response = await s3_client.get_object(
                    Bucket=config.S3_BUCKET, Key=gen_key
                )
                gen_data = await response["Body"].read()
                gen_img = Image.open(io.BytesIO(gen_data))

                result = adversarial_transform(gen_img, **params)

                if dry_run:
                    print(f"  [DRY RUN] {img['base_image_id']}")
                    return True

                output_key = f"generated/{img['category']}/{output_model}/{img['source']}/{img['base_image_id']}_edited.jpg"
                output_s3_path = f"s3://{config.S3_BUCKET}/{output_key}"

                jpeg_buffer = io.BytesIO()
                result.save(jpeg_buffer, format="JPEG", quality=95)
                jpeg_buffer.seek(0)

                await s3_client.put_object(
                    Bucket=config.S3_BUCKET,
                    Key=output_key,
                    Body=jpeg_buffer.getvalue(),
                    ContentType="image/jpeg",
                )

                storage.insert_generated_image(
                    base_image_id=img["base_image_id"],
                    generator=output_generator,
                    model=output_model,
                    s3_path=output_s3_path,
                    prompt=f"Adversarial transform ({output_model})",
                )

                print(f"  ✓ {img['base_image_id']}")
                return True

        except Exception as e:
            print(f"  ✗ {img['base_image_id']}: {e}")
            return False


async def process_batch_async(
    generator: str,
    model: str,
    category: str = None,
    limit: int = None,
    dry_run: bool = False,
    output_generator: str = "adversarial",
    output_model: str = None,
    group: int = None,
    concurrency: int = 10,
    version: str = None,
):
    """Process all generated images through adversarial transform."""
    version = version or DEFAULT_VERSION
    if output_model is None:
        output_model = f"adversarial-{version}-{generator}"

    query = """
        SELECT gi.id, gi.base_image_id, gr.s3_path as gen_path,
               br.s3_path as base_path, i.category, i.source
        FROM generated_images gi
        JOIN image_refs gr ON gi.image_ref_id = gr.id
        JOIN images i ON gi.base_image_id = i.id
        JOIN image_refs br ON i.image_ref_id = br.id
        WHERE gi.generator = ? AND gi.model = ?
    """
    params = [generator, model]

    if category:
        query += " AND i.category = ?"
        params.append(category)

    if group is not None:
        query += ' AND i."group" = ?'
        params.append(group)

    query += f"""
        AND gi.base_image_id NOT IN (
            SELECT base_image_id FROM generated_images
            WHERE generator = '{output_generator}' AND model = '{output_model}'
        )
    """

    query += " ORDER BY gi.id"
    if limit:
        query += f" LIMIT {limit}"

    with storage.get_db() as conn:
        cursor = conn.execute(query, params)
        images = [dict(row) for row in cursor.fetchall()]

    print(
        f"Processing {len(images)} images with {output_model} (concurrency={concurrency})"
    )

    if not images:
        print("No images to process")
        return 0

    semaphore = asyncio.Semaphore(concurrency)
    session = aioboto3.Session()

    tasks = [
        process_single_async(
            session, img, output_generator, output_model, dry_run, semaphore, version
        )
        for img in images
    ]

    results = await asyncio.gather(*tasks)
    success_count = sum(1 for r in results if r)

    print(f"\nDone! Processed {success_count}/{len(images)} images")
    return success_count


def process_batch(
    generator: str,
    model: str,
    category: str = None,
    limit: int = None,
    dry_run: bool = False,
    output_generator: str = "adversarial",
    output_model: str = None,
    group: int = None,
    concurrency: int = 10,
    version: str = None,
):
    """Process all generated images through adversarial transform."""
    return asyncio.run(
        process_batch_async(
            generator=generator,
            model=model,
            category=category,
            limit=limit,
            dry_run=dry_run,
            output_generator=output_generator,
            output_model=output_model,
            group=group,
            concurrency=concurrency,
            version=version,
        )
    )


def process_local(
    model: str,
    input_dir: str,
    output_dir: str,
    classes: list = None,
    versions: list = None,
    seed: int = 42,
):
    """Process local images through adversarial perturbations.

    Finds all images matching the given model in input_dir, applies specified
    version transforms, saves results to output_dir preserving directory structure,
    and prints LaTeX code for a figure.
    """
    from pathlib import Path

    input_path = Path(input_dir)
    output_path = Path(output_dir)

    if not input_path.exists():
        print(f"Error: Input directory {input_dir} does not exist")
        return

    # Find all model-specific images across category subdirectories
    entries = []  # list of (category, filename, filepath)
    for category_dir in sorted(input_path.iterdir()):
        if not category_dir.is_dir():
            continue
        category = category_dir.name
        if classes and category not in classes:
            continue
        for img_file in sorted(category_dir.iterdir()):
            if not img_file.is_file():
                continue
            # Match files containing the model name but not already perturbed (_v4/_v7)
            name = img_file.name
            if model in name and not any(name.endswith(f"_{v}.jpg") for v in VERSIONS):
                entries.append((category, name, img_file))

    if not entries:
        print(f"No images found for model '{model}' in {input_dir}")
        return

    print(f"Found {len(entries)} images for model '{model}'")

    # Process each image through specified versions
    versions_to_apply = versions or ["v4", "v7"]
    results = []  # list of (category, original_relpath, {version: relpath, ...})

    for category, filename, filepath in entries:
        # Create output subdirectory
        out_category_dir = output_path / category
        out_category_dir.mkdir(parents=True, exist_ok=True)

        img = Image.open(filepath)
        stem = filepath.stem
        perturbed_paths = {}

        for version in versions_to_apply:
            params = get_version_params(version)
            params["seed"] = seed
            result = adversarial_transform(img, **params)

            out_filename = f"{stem}_{version}.jpg"
            out_filepath = out_category_dir / out_filename
            result.save(out_filepath, quality=95)
            perturbed_paths[version] = f"{category}/{out_filename}"
            print(f"  Saved {out_filepath}")

        original_relpath = f"{category}/{filename}"
        results.append((category, original_relpath, perturbed_paths))

    print(f"\nProcessed {len(results)} images")

    # Generate LaTeX figure code
    # Paths are relative to the AIGC_detection_benchmarking/ directory
    input_dir_name = Path(input_dir).name  # e.g. "generated_images"
    output_dir_name = Path(output_dir).name  # e.g. "perturbed_images"

    num_cols = 1 + 1 + len(versions_to_apply)  # class + original + versions
    col_width = round(0.9 / num_cols, 2)
    col_spec = "c" * (1 + len(versions_to_apply))  # original + version columns
    version_headers = " & ".join(rf"\textbf{{{v}}}" for v in versions_to_apply)
    versions_label = ", ".join(versions_to_apply)

    latex_lines = []
    latex_lines.append(r"\begin{figure*}[htbp]")
    latex_lines.append(r"\centering")
    latex_lines.append("")
    latex_lines.append(rf"\setlength{{\colwidth}}{{{col_width}\textwidth}}")
    latex_lines.append("")
    latex_lines.append(r"\setlength{\tabcolsep}{2pt}")
    latex_lines.append(r"\renewcommand{\arraystretch}{0.4}")
    latex_lines.append("")
    latex_lines.append(r"\newcommand{\perturbcell}[1]{%")
    latex_lines.append(
        r"\includegraphics[width=\colwidth,height=\colwidth,keepaspectratio]{#1}%"
    )
    latex_lines.append(r"}")
    latex_lines.append("")
    latex_lines.append(
        r"\begin{adjustbox}{max width=\textwidth, max height=0.92\textheight}"
    )
    latex_lines.append(
        rf"\begin{{tabular}}{{!{{\vrule width 1.2pt}}c|{col_spec}!{{\vrule width 1.2pt}}}}"
    )
    latex_lines.append(
        r"\noalign{\global\setlength{\arrayrulewidth}{1.2pt}}\hline\noalign{\global\setlength{\arrayrulewidth}{0.4pt}}"
    )
    latex_lines.append(
        rf"\rule{{0pt}}{{14pt}}\textbf{{Image Class}} & \textbf{{Original}} & {version_headers} \\[4pt]"
    )
    latex_lines.append(
        r"\noalign{\global\setlength{\arrayrulewidth}{1.2pt}}\hline\noalign{\global\setlength{\arrayrulewidth}{0.4pt}}"
    )
    latex_lines.append("")

    for i, (category, orig_rel, perturbed_paths) in enumerate(results):
        display_name = category.replace("_", " ")
        orig_path = f"{input_dir_name}/{orig_rel}"

        prefix = r"\rule{0pt}{12pt}" if i == 0 else ""
        latex_lines.append(
            rf"{prefix}\raisebox{{6pt}}{{\ttfamily{{\footnotesize {display_name}}}}}"
        )
        latex_lines.append(rf"& \perturbcell{{{orig_path}}}")
        for v in versions_to_apply:
            v_path = f"{output_dir_name}/{perturbed_paths[v]}"
            latex_lines.append(rf"& \perturbcell{{{v_path}}}")
        if i < len(results) - 1:
            latex_lines.append(r"\\[6pt]")
        else:
            latex_lines.append(r"\\[2pt]")
            latex_lines.append(
                r"\noalign{\global\setlength{\arrayrulewidth}{1.2pt}}\hline\noalign{\global\setlength{\arrayrulewidth}{0.4pt}}"
            )
        latex_lines.append("")

    latex_lines.append(r"\end{tabular}")
    latex_lines.append(r"\end{adjustbox}")
    model_short = model.replace("-", " ").title()
    latex_lines.append(
        rf"\caption{{Adversarial perturbations ({versions_label}) applied to {model_short} generated images by image class.}}"
    )
    latex_lines.append(r"\label{fig:perturbed_images}")
    latex_lines.append(r"\end{figure*}")

    latex_code = "\n".join(latex_lines)
    print("\n% --- LaTeX figure code ---")
    print(latex_code)
    print("% --- End LaTeX figure code ---")

    return latex_code


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Adversarial image transformations")
    subparsers = parser.add_subparsers(dest="command")

    # Test command
    test_parser = subparsers.add_parser("test", help="Test on a single image")
    test_parser.add_argument("--output", "-o", default="tmp/adversarial_test.jpg")
    test_parser.add_argument(
        "--version", "-v", choices=list(VERSIONS.keys()), default=DEFAULT_VERSION
    )

    # Batch command
    batch_parser = subparsers.add_parser("batch", help="Process batch of images")
    batch_parser.add_argument("--generator", required=True)
    batch_parser.add_argument("--model", "-m", required=True)
    batch_parser.add_argument("--category", "-c", default=None)
    batch_parser.add_argument("--limit", "-l", type=int, default=None)
    batch_parser.add_argument("--dry-run", "-n", action="store_true")
    batch_parser.add_argument("--concurrency", "-p", type=int, default=5)
    batch_parser.add_argument("--group", "-g", type=int, default=None)
    batch_parser.add_argument(
        "--version", "-v", choices=list(VERSIONS.keys()), default=DEFAULT_VERSION
    )

    # Local command
    local_parser = subparsers.add_parser(
        "local", help="Process local images through v4 and v7 perturbations"
    )
    local_parser.add_argument(
        "--model",
        "-m",
        required=True,
        help="Model name to select images (e.g. grok-imagine-image-beta)",
    )
    local_parser.add_argument(
        "--input-dir",
        default="./AIGC_detection_benchmarking/generated_images",
        help="Input directory with generated images",
    )
    local_parser.add_argument(
        "--output-dir",
        default="./AIGC_detection_benchmarking/perturbed_images",
        help="Output directory for perturbed images",
    )
    local_parser.add_argument(
        "--classes",
        nargs="+",
        default=None,
        help="Image classes to include (e.g. food receipts time)",
    )
    local_parser.add_argument(
        "--versions",
        nargs="+",
        choices=list(VERSIONS.keys()),
        default=None,
        help="Versions to apply (default: v4 v7)",
    )
    local_parser.add_argument("--seed", type=int, default=42, help="Random seed")

    args = parser.parse_args()

    if args.command == "test":
        process_single(
            gen_s3_path=f"s3://{config.S3_BUCKET}/generated/delivery_proof/grok-imagine-image-beta/pixabay/pixabay_3163100_edited.png",
            output_path=args.output,
            version=args.version,
        )
    elif args.command == "batch":
        process_batch(
            generator=args.generator,
            model=args.model,
            category=args.category,
            limit=args.limit,
            dry_run=args.dry_run,
            output_generator="adversarial",
            group=args.group,
            concurrency=args.concurrency,
            version=args.version,
        )
    elif args.command == "local":
        process_local(
            model=args.model,
            input_dir=args.input_dir,
            output_dir=args.output_dir,
            classes=args.classes,
            versions=args.versions,
            seed=args.seed,
        )
    else:
        parser.print_help()
