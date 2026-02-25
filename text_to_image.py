#!/usr/bin/env python3
"""Generate images from text prompts stored in database."""

import argparse
import asyncio
import base64
from abc import ABC, abstractmethod
from typing import Optional, Tuple

import aiohttp
import boto3

import config
import storage


class TextToImageGenerator(ABC):
    """Base class for text-to-image generation."""

    name: str = "base"
    generator_name: str = "base"

    @abstractmethod
    def generate(self, prompt: str) -> bytes:
        """Generate an image from a text prompt. Returns image bytes."""
        raise NotImplementedError

    async def generate_async(
        self, prompt: str, session: aiohttp.ClientSession = None
    ) -> bytes:
        """Async version of generate."""
        return self.generate(prompt)


class GrokTextGenerator(TextToImageGenerator):
    """Grok text-to-image generation."""

    name = "grok-imagine-image-beta"
    generator_name = "grok-t2i"

    def __init__(self, api_key: str = None, model: str = "grok-imagine-image-beta"):
        self.api_key = api_key or config.GROK_API_KEY
        self.model = model
        self.api_base = "https://api.x.ai/v1"

    def generate(self, prompt: str) -> bytes:
        """Generate image using Grok API."""
        return asyncio.get_event_loop().run_until_complete(self.generate_async(prompt))

    async def generate_async(
        self, prompt: str, session: aiohttp.ClientSession = None
    ) -> bytes:
        """Async version of generate."""
        url = f"{self.api_base}/images/generations"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "prompt": prompt,
            "model": self.model,
            "n": 1,
            "response_format": "b64_json",
        }

        close_session = False
        if session is None:
            session = aiohttp.ClientSession()
            close_session = True

        try:
            async with session.post(
                url,
                json=payload,
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=120),
            ) as response:
                if response.status != 200:
                    text = await response.text()
                    raise RuntimeError(f"Grok API error {response.status}: {text}")

                result = await response.json()

            if "data" not in result or len(result["data"]) == 0:
                raise RuntimeError(f"Unexpected Grok response: {result}")

            img_data = result["data"][0]

            if "b64_json" in img_data:
                return base64.b64decode(img_data["b64_json"])
            elif "url" in img_data:
                async with session.get(
                    img_data["url"], timeout=aiohttp.ClientTimeout(total=60)
                ) as img_response:
                    if img_response.status != 200:
                        raise RuntimeError(f"Failed to download from {img_data['url']}")
                    return await img_response.read()

            raise RuntimeError(f"No image data in response: {img_data}")
        finally:
            if close_session:
                await session.close()


class FalTextGenerator(TextToImageGenerator):
    """Fal.ai text-to-image generation (supports multiple models)."""

    def __init__(
        self,
        api_key: str = None,
        model: str = "flux-pro/v1.1",
        name: str = None,
        generator_name: str = None,
    ):
        self.api_key = api_key or config.FAL_API_KEY
        self.model = model
        self.name = name or f"fal-{model}"
        self.generator_name = generator_name or "fal-t2i"
        self.api_url = f"https://fal.run/fal-ai/{model}"

    def generate(self, prompt: str) -> bytes:
        """Generate image using Fal API."""
        return asyncio.get_event_loop().run_until_complete(self.generate_async(prompt))

    async def generate_async(
        self, prompt: str, session: aiohttp.ClientSession = None
    ) -> bytes:
        """Async version of generate using Fal API."""
        headers = {
            "Authorization": f"Key {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "prompt": prompt,
            "image_size": {
                "width": 1024,
                "height": 1024,
            },
            "num_images": 1,
            "seed": config.SEED,
            "enable_safety_checker": False,
        }

        close_session = False
        if session is None:
            session = aiohttp.ClientSession()
            close_session = True

        try:
            async with session.post(
                self.api_url,
                json=payload,
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=180),
            ) as response:
                if response.status != 200:
                    text = await response.text()
                    raise RuntimeError(f"Fal API error {response.status}: {text}")

                result = await response.json()

            if "images" not in result or len(result["images"]) == 0:
                raise RuntimeError(f"Unexpected Fal response: {result}")

            image_url = result["images"][0]["url"]

            async with session.get(
                image_url, timeout=aiohttp.ClientTimeout(total=60)
            ) as img_response:
                if img_response.status != 200:
                    raise RuntimeError(f"Failed to download from {image_url}")
                return await img_response.read()

        finally:
            if close_session:
                await session.close()


class OpenAITextGenerator(TextToImageGenerator):
    """GPT Image 1.5 text-to-image via Fal AI API."""

    name = "gpt-image-1.5"
    generator_name = "openai-t2i"

    def __init__(self, api_key: str = None):
        self.api_key = api_key or config.FAL_API_KEY
        self.api_url = "https://fal.run/fal-ai/gpt-image-1.5"

    def generate(self, prompt: str) -> bytes:
        """Generate image using GPT Image 1.5 via Fal API."""
        return asyncio.get_event_loop().run_until_complete(self.generate_async(prompt))

    async def generate_async(
        self, prompt: str, session: aiohttp.ClientSession = None
    ) -> bytes:
        """Generate image from text prompt (async)."""
        headers = {
            "Authorization": f"Key {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "prompt": prompt,
            "image_size": "1024x1024",
            "quality": "high",
            "output_format": "png",
        }

        close_session = False
        if session is None:
            session = aiohttp.ClientSession()
            close_session = True

        try:
            async with session.post(
                self.api_url,
                json=payload,
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=180),
            ) as response:
                if response.status != 200:
                    text = await response.text()
                    raise RuntimeError(
                        f"GPT Image/Fal API error {response.status}: {text}"
                    )

                result = await response.json()

            if "images" not in result or len(result["images"]) == 0:
                raise RuntimeError(f"Unexpected GPT Image response: {result}")

            image_url = result["images"][0]["url"]

            async with session.get(
                image_url, timeout=aiohttp.ClientTimeout(total=60)
            ) as img_response:
                if img_response.status != 200:
                    raise RuntimeError(f"Failed to download from {image_url}")
                return await img_response.read()
        finally:
            if close_session:
                await session.close()


class GeminiTextGenerator(TextToImageGenerator):
    """Google Gemini text-to-image generation."""

    name = "gemini-3-pro-image-preview"
    generator_name = "gemini-t2i"

    def __init__(self, api_key: str = None, model: str = "gemini-3-pro-image-preview"):
        self.api_key = api_key or config.GEMINI_API_KEY
        self.model = model
        self.name = model
        self.api_base = "https://generativelanguage.googleapis.com/v1beta"

    def generate(self, prompt: str) -> bytes:
        """Generate image using Gemini API."""
        return asyncio.get_event_loop().run_until_complete(self.generate_async(prompt))

    async def generate_async(
        self, prompt: str, session: aiohttp.ClientSession = None
    ) -> bytes:
        """Generate image from text prompt (async)."""
        url = f"{self.api_base}/models/{self.model}:generateContent"

        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"responseModalities": ["Image"]},
        }

        headers = {
            "x-goog-api-key": self.api_key,
            "Content-Type": "application/json",
        }

        close_session = False
        if session is None:
            session = aiohttp.ClientSession()
            close_session = True

        try:
            async with session.post(
                url,
                json=payload,
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=180),
            ) as response:
                if response.status != 200:
                    text = await response.text()
                    raise RuntimeError(f"Gemini API error {response.status}: {text}")

                result = await response.json()

            if "candidates" not in result or len(result["candidates"]) == 0:
                raise RuntimeError(f"No candidates in Gemini response: {result}")

            candidate = result["candidates"][0]
            if "content" not in candidate or "parts" not in candidate["content"]:
                raise RuntimeError(f"No content parts in Gemini response: {candidate}")

            # Find the image part in the response
            for part in candidate["content"]["parts"]:
                if "inlineData" in part:
                    img_data = part["inlineData"]
                    return base64.b64decode(img_data["data"])
                elif "inline_data" in part:
                    img_data = part["inline_data"]
                    return base64.b64decode(img_data["data"])

            raise RuntimeError(
                f"No image found in Gemini response parts: {candidate['content']['parts']}"
            )
        finally:
            if close_session:
                await session.close()


class GeminiReplicateTextGenerator(TextToImageGenerator):
    """Google Gemini via Replicate (nano-banana-pro model). Same output as GeminiTextGenerator."""

    name = "gemini-3-pro-image-preview"  # Same as direct Gemini
    generator_name = "gemini-t2i"  # Same as direct Gemini

    def __init__(self, api_token: str = None, model: str = "google/nano-banana-pro"):
        self.api_token = api_token or config.REPLICATE_API_TOKEN
        self.model = model
        self.api_base = "https://api.replicate.com/v1"

    def generate(self, prompt: str) -> bytes:
        """Generate image using Replicate API."""
        return asyncio.get_event_loop().run_until_complete(self.generate_async(prompt))

    async def generate_async(
        self, prompt: str, session: aiohttp.ClientSession = None
    ) -> bytes:
        """Generate image from text prompt (async)."""
        headers = {
            "Authorization": f"Bearer {self.api_token}",
            "Content-Type": "application/json",
        }

        payload = {
            "input": {
                "prompt": prompt,
                "resolution": "2K",
                "output_format": "jpg",
            }
        }

        close_session = False
        if session is None:
            session = aiohttp.ClientSession()
            close_session = True

        try:
            async with session.post(
                f"{self.api_base}/models/{self.model}/predictions",
                json=payload,
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=300),
            ) as response:
                if response.status not in (200, 201):
                    text = await response.text()
                    raise RuntimeError(f"Replicate API error {response.status}: {text}")
                result = await response.json()

            # Poll if not completed
            if result.get("status") not in ("succeeded", "failed", "canceled"):
                poll_url = (
                    result.get("urls", {}).get("get")
                    or f"{self.api_base}/predictions/{result['id']}"
                )
                for _ in range(120):
                    await asyncio.sleep(1)
                    async with session.get(poll_url, headers=headers) as poll_resp:
                        result = await poll_resp.json()
                        if result.get("status") in ("succeeded", "failed", "canceled"):
                            break

            if result.get("status") != "succeeded":
                raise RuntimeError(f"Replicate prediction failed: {result}")

            output_url = result.get("output")
            if isinstance(output_url, list):
                output_url = output_url[0] if output_url else None
            if not output_url:
                raise RuntimeError(f"No output URL in Replicate response: {result}")

            async with session.get(output_url) as img_resp:
                return await img_resp.read()
        finally:
            if close_session:
                await session.close()


class GeminiFalTextGenerator(TextToImageGenerator):
    """Google Gemini via Fal.ai (nano-banana-pro model). Same output as GeminiTextGenerator."""

    name = "gemini-3-pro-image-preview"  # Same as direct Gemini
    generator_name = "gemini-t2i"  # Same as direct Gemini

    def __init__(self, api_key: str = None):
        self.api_key = api_key or config.FAL_API_KEY
        self.api_url = "https://fal.run/fal-ai/nano-banana-pro"

    def generate(self, prompt: str) -> bytes:
        """Generate image using Fal API."""
        return asyncio.get_event_loop().run_until_complete(self.generate_async(prompt))

    async def generate_async(
        self, prompt: str, session: aiohttp.ClientSession = None
    ) -> bytes:
        """Generate image from text prompt (async)."""
        headers = {
            "Authorization": f"Key {self.api_key}",
            "Content-Type": "application/json",
        }

        payload = {
            "prompt": prompt,
        }

        close_session = False
        if session is None:
            session = aiohttp.ClientSession()
            close_session = True

        try:
            async with session.post(
                self.api_url,
                json=payload,
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=300),
            ) as response:
                if response.status != 200:
                    text = await response.text()
                    raise RuntimeError(f"Fal API error {response.status}: {text}")
                result = await response.json()

            if "images" not in result or len(result["images"]) == 0:
                raise RuntimeError(f"Unexpected Fal response: {result}")

            image_url = result["images"][0]["url"]

            async with session.get(
                image_url, timeout=aiohttp.ClientTimeout(total=60)
            ) as img_resp:
                if img_resp.status != 200:
                    raise RuntimeError(f"Failed to download from {image_url}")
                return await img_resp.read()
        finally:
            if close_session:
                await session.close()


# Registry of available text-to-image generators
TEXT_TO_IMAGE_GENERATORS = {
    "grok": GrokTextGenerator,
    "flux-pro": lambda: FalTextGenerator(
        model="flux-pro/v1.1", name="flux-pro-v1.1", generator_name="flux-pro-t2i"
    ),
    "flux-dev": lambda: FalTextGenerator(
        model="flux/dev", name="flux-dev", generator_name="flux-dev-t2i"
    ),
    "seedream": lambda: FalTextGenerator(
        model="bytedance/seedream/v4.5/text-to-image",
        name="seedream-v4.5-1k-t2i",
        generator_name="seedream-t2i",
    ),
    "qwen": lambda: FalTextGenerator(
        model="qwen-image-2512",
        name="qwen-image-2512",
        generator_name="qwen-t2i",
    ),
    "openai": OpenAITextGenerator,
    "gemini": GeminiTextGenerator,
    "gemini-fal": GeminiFalTextGenerator,
    "gemini-replicate": GeminiReplicateTextGenerator,
}


def get_generator(name: str) -> TextToImageGenerator:
    """Get a text-to-image generator by name."""
    if name not in TEXT_TO_IMAGE_GENERATORS:
        raise ValueError(
            f"Unknown generator: {name}. Available: {list(TEXT_TO_IMAGE_GENERATORS.keys())}"
        )
    gen = TEXT_TO_IMAGE_GENERATORS[name]
    return gen() if callable(gen) else gen


async def process_single_async(
    session: aiohttp.ClientSession,
    s3_client,
    generator: TextToImageGenerator,
    img: dict,
    dry_run: bool = False,
) -> Tuple[str, str, Optional[str]]:
    """Process a single image (async).

    Returns:
        Tuple of (image_id, status, message)
    """
    image_id = img["id"]
    prompt = img["prompt"]

    try:
        # Generate image
        image_bytes = await generator.generate_async(prompt, session)

        if dry_run:
            return (image_id, "SUCCESS", "[DRY RUN] Would upload")

        # Upload to S3
        output_key = f"generated/{img['category']}/{generator.name}/{img['source']}/{image_id}_t2i.png"
        output_s3_path = f"s3://{config.S3_BUCKET}/{output_key}"

        s3_client.put_object(
            Bucket=config.S3_BUCKET,
            Key=output_key,
            Body=image_bytes,
            ContentType="image/png",
        )

        # Save to DB
        storage.insert_generated_image(
            base_image_id=image_id,
            generator=generator.generator_name,
            model=generator.name,
            s3_path=output_s3_path,
            prompt=prompt,
        )

        return (image_id, "SUCCESS", output_key)

    except Exception as e:
        return (image_id, "FAILED", str(e))


async def process_batch_async(
    generator_name: str,
    category: str = None,
    limit: int = None,
    dry_run: bool = False,
    concurrency: int = 5,
    group: int = None,
):
    """Generate images for all prompts (async with concurrency).

    Args:
        generator_name: Which generator to use
        category: Filter by category
        limit: Max images to process
        dry_run: If True, don't upload or save
        concurrency: Number of parallel requests
        group: Filter by group (0, 1, 2, etc.)
    """
    generator = get_generator(generator_name)
    s3_client = boto3.client("s3", region_name=config.S3_REGION)

    # Get images with prompts (using gemini-3-pro-preview model)
    images = storage.get_images_with_prompt(
        model="gemini-3-pro-preview", category=category, group=group
    )

    # Filter out those that already have this generator's output
    filtered = []
    for img in images:
        if not storage.has_generated_version(
            img["id"], generator.generator_name, generator.name
        ):
            filtered.append(img)

    if limit:
        filtered = filtered[:limit]

    print(
        f"Processing {len(filtered)} images with {generator.name} (concurrency={concurrency})"
    )
    print("=" * 60)

    success_count = 0
    failed_count = 0

    async with aiohttp.ClientSession() as session:
        # Process in batches
        for i in range(0, len(filtered), concurrency):
            batch = filtered[i : i + concurrency]
            batch_num = i // concurrency + 1
            total_batches = (len(filtered) + concurrency - 1) // concurrency

            print(f"\nBatch {batch_num}/{total_batches} ({len(batch)} images)")

            # Create tasks for this batch
            tasks = [
                process_single_async(session, s3_client, generator, img, dry_run)
                for img in batch
            ]

            # Run batch concurrently
            results = await asyncio.gather(*tasks)

            # Process results
            for image_id, status, message in results:
                if status == "SUCCESS":
                    success_count += 1
                    print(f"  [{image_id}] {status}: {message}")
                else:
                    failed_count += 1
                    print(f"  [{image_id}] {status}: {message}")

    print(f"\n{'=' * 60}")
    print(f"Done! Success: {success_count}, Failed: {failed_count}")


def process_batch(
    generator_name: str,
    category: str = None,
    limit: int = None,
    dry_run: bool = False,
    concurrency: int = 5,
    group: int = None,
):
    """Generate images for all prompts that don't have a generated version."""
    asyncio.run(
        process_batch_async(
            generator_name=generator_name,
            category=category,
            limit=limit,
            dry_run=dry_run,
            concurrency=concurrency,
            group=group,
        )
    )


def process_single(
    image_id: str,
    generator_name: str,
    dry_run: bool = False,
    output_path: str = None,
) -> Optional[str]:
    """Generate an image from the prompt stored for this image ID.

    Args:
        image_id: Base image ID with stored prompt
        generator_name: Which generator to use
        dry_run: If True, don't upload or save
        output_path: Optional local path to save image

    Returns:
        S3 path of generated image, or local path if output_path specified
    """
    # Get prompt from DB
    prompt_record = storage.get_image_prompt(image_id)
    if not prompt_record:
        raise ValueError(f"No prompt found for image: {image_id}")

    prompt = prompt_record["prompt"]
    print(f"Prompt: {prompt[:100]}...")

    # Get base image metadata
    img = storage.get_image_by_id(image_id)
    if not img:
        raise ValueError(f"Image not found: {image_id}")

    # Generate
    generator = get_generator(generator_name)
    print(f"Generating with {generator.name}...")

    image_bytes = generator.generate(prompt)

    if output_path:
        with open(output_path, "wb") as f:
            f.write(image_bytes)
        print(f"Saved to {output_path}")
        return output_path

    if dry_run:
        print("[DRY RUN] Would upload to S3")
        return None

    # Upload to S3
    s3_client = boto3.client("s3", region_name=config.S3_REGION)
    output_key = f"generated/{img['category']}/{generator.name}/{img['source']}/{image_id}_t2i.png"
    output_s3_path = f"s3://{config.S3_BUCKET}/{output_key}"

    s3_client.put_object(
        Bucket=config.S3_BUCKET,
        Key=output_key,
        Body=image_bytes,
        ContentType="image/png",
    )
    print(f"Uploaded to {output_s3_path}")

    # Save to DB
    storage.insert_generated_image(
        base_image_id=image_id,
        generator=generator.generator_name,
        model=generator.name,
        s3_path=output_s3_path,
        prompt=prompt,
    )

    return output_s3_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate images from text prompts")
    subparsers = parser.add_subparsers(dest="command")

    # Single image
    single_parser = subparsers.add_parser("single", help="Process single image")
    single_parser.add_argument("image_id", help="Image ID with stored prompt")
    single_parser.add_argument(
        "--generator",
        required=True,
        choices=list(TEXT_TO_IMAGE_GENERATORS.keys()),
    )
    single_parser.add_argument("-o", "--output", help="Local output path")
    single_parser.add_argument("--dry-run", "-n", action="store_true")

    # Batch processing
    batch_parser = subparsers.add_parser("batch", help="Process batch of images")
    batch_parser.add_argument(
        "--generator",
        required=True,
        choices=list(TEXT_TO_IMAGE_GENERATORS.keys()),
    )
    batch_parser.add_argument("--category", "-c", help="Filter by category")
    batch_parser.add_argument("--limit", "-l", type=int, help="Max images")
    batch_parser.add_argument("--dry-run", "-n", action="store_true")
    batch_parser.add_argument(
        "--concurrency",
        "-p",
        type=int,
        default=5,
        help="Number of parallel requests (default: 5)",
    )
    batch_parser.add_argument(
        "--group",
        "-g",
        type=int,
        default=None,
        help="Only process images in this group (0, 1, 2, etc.)",
    )

    # Direct generation (no DB)
    direct_parser = subparsers.add_parser(
        "direct", help="Generate from prompt directly"
    )
    direct_parser.add_argument("prompt", help="Text prompt")
    direct_parser.add_argument(
        "--generator",
        required=True,
        choices=list(TEXT_TO_IMAGE_GENERATORS.keys()),
    )
    direct_parser.add_argument(
        "-o", "--output", default="tmp/t2i_output.png", help="Output path"
    )

    # List available generators
    list_parser = subparsers.add_parser("list", help="List available generators")

    args = parser.parse_args()

    if args.command == "single":
        process_single(
            args.image_id,
            generator_name=args.generator,
            dry_run=args.dry_run,
            output_path=args.output,
        )
    elif args.command == "batch":
        process_batch(
            generator_name=args.generator,
            category=args.category,
            limit=args.limit,
            dry_run=args.dry_run,
            concurrency=args.concurrency,
            group=args.group,
        )
    elif args.command == "direct":
        generator = get_generator(args.generator)
        print(f"Generating with {generator.name}...")
        print(f"Prompt: {args.prompt[:100]}...")
        image_bytes = generator.generate(args.prompt)
        with open(args.output, "wb") as f:
            f.write(image_bytes)
        print(f"Saved to {args.output}")
    elif args.command == "list":
        print("Available text-to-image generators:")
        for name in TEXT_TO_IMAGE_GENERATORS:
            gen = get_generator(name)
            print(f"  {name}: {gen.name} ({gen.generator_name})")
    else:
        parser.print_help()
