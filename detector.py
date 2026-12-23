#!/usr/bin/env python3
"""AI image detection pipeline with pluggable detector backends."""

import asyncio
import signal
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional, Tuple

import io

import aiohttp
import boto3
import json
from PIL import Image

import config
import storage


@dataclass
class DetectionResult:
    """Result from an AI detector."""

    ai_score: float  # 0.0 = definitely real, 1.0 = definitely AI
    raw_response: dict
    metadata: dict = None


class ImageDetector(ABC):
    """Base class for AI detection APIs."""

    name: str = "base"
    requires_url: bool = False  # If True, use presigned URL instead of bytes

    @abstractmethod
    async def detect_async(
        self,
        image_bytes: bytes,
        session: aiohttp.ClientSession,
        presigned_url: str = None,
    ) -> DetectionResult:
        """Detect if an image is AI-generated. Returns DetectionResult."""
        raise NotImplementedError


class VerifliedDetector(ImageDetector):
    """Send original image bytes to the Veriflied v1 API."""

    name = "veriflied"
    api_url = (
        "https://verifly-api.grayisland-05f78861.swedencentral.azurecontainerapps.io"
        "/customer/v1/predict"
    )

    def __init__(self, api_key: str = None):
        self.api_key = (api_key or config.VERIFLIED_KEY).strip()
        if not self.api_key:
            raise ValueError("Set VERIFLIED_KEY to use Veriflied")

    async def detect_async(
        self,
        image_bytes: bytes,
        session: aiohttp.ClientSession,
        presigned_url: str = None,
    ) -> DetectionResult:
        with Image.open(io.BytesIO(image_bytes)) as image:
            mime = Image.MIME.get(image.format, "application/octet-stream")
            filename = "image." + image.format.lower()
        form = aiohttp.FormData()
        form.add_field("image", image_bytes, filename=filename, content_type=mime)
        # Accepted uploads can consume quota even when analysis fails.
        async with session.post(
            self.api_url,
            headers={"X-API-Key": self.api_key},
            data=form,
            allow_redirects=False,
            timeout=aiohttp.ClientTimeout(total=60),
        ) as response:
            if response.status != 200:
                raise RuntimeError(f"Veriflied API returned HTTP {response.status}")
            payload = await response.json()

        predictions = payload.get("predictions") if isinstance(payload, dict) else None
        if not isinstance(predictions, list) or len(predictions) != 1 or payload.get("error"):
            raise ValueError("Expected one Veriflied prediction")
        prediction = predictions[0]
        if not isinstance(prediction, dict) or prediction.get("error"):
            raise ValueError("Veriflied analysis failed")
        display = prediction.get("display")
        if not isinstance(display, dict):
            raise ValueError("Missing Veriflied display result")
        score, band = display.get("score"), display.get("band")
        if band not in ("AI_GENERATED", "PROBABLY_REAL", "REAL"):
            raise ValueError("Unknown Veriflied band")
        if type(score) not in (int, float) or not 0 <= score <= 100:
            raise ValueError("Invalid Veriflied score")
        # Exclude image metadata, provenance and account quota from the database.
        return DetectionResult(
            ai_score=score / 100.0,
            raw_response={"display": {"score": score, "band": band}},
        )


class SightEngineDetector(ImageDetector):
    """SightEngine AI detection API."""

    name = "sightengine"

    def __init__(
        self,
        api_user: str = None,
        api_secret: str = None,
    ):
        self.api_user = api_user or config.SIGHTENGINE_API_USER
        self.api_secret = api_secret or config.SIGHTENGINE_API_SECRET
        self.api_url = "https://api.sightengine.com/1.0/check.json"

    async def detect_async(
        self,
        image_bytes: bytes,
        session: aiohttp.ClientSession,
        presigned_url: str = None,
    ) -> DetectionResult:
        """Detect if an image is AI-generated using SightEngine API."""
        # Prepare multipart form data
        form = aiohttp.FormData()
        form.add_field(
            "media",
            image_bytes,
            filename="image.jpg",
            content_type="image/jpeg",
        )
        form.add_field("models", "genai,deepfake")
        form.add_field("api_user", self.api_user)
        form.add_field("api_secret", self.api_secret)

        async with session.post(
            self.api_url,
            data=form,
            timeout=aiohttp.ClientTimeout(total=60),
        ) as response:
            result = await response.json()

            if response.status != 200 or result.get("status") != "success":
                raise RuntimeError(f"SightEngine API error: {result}")

            # Extract AI score from response
            ai_score = result.get("type", {}).get("ai_generated", 0.0)

            return DetectionResult(
                ai_score=ai_score,
                raw_response=result,
            )


class AIorNotDetector(ImageDetector):
    """AI or Not detection API."""

    name = "aiornot"

    def __init__(self, api_key: str = None):
        self.api_key = api_key or config.AIORNOT_API_KEY
        self.api_url = "https://api.aiornot.com/v2/image/sync"

    async def detect_async(
        self,
        image_bytes: bytes,
        session: aiohttp.ClientSession,
        presigned_url: str = None,
    ) -> DetectionResult:
        """Detect if an image is AI-generated using AI or Not API."""
        # Prepare multipart form data
        form = aiohttp.FormData()
        form.add_field(
            "image",
            image_bytes,
            filename="image.jpg",
            content_type="image/jpeg",
        )

        headers = {"Authorization": f"Bearer {self.api_key}"}

        async with session.post(
            self.api_url,
            data=form,
            headers=headers,
            timeout=aiohttp.ClientTimeout(total=60),
            params={"only": "ai_generated"},
        ) as response:
            result = await response.json()

            if response.status != 200:
                raise RuntimeError(f"AI or Not API error: {result}")

            # Extract AI score from response
            # verdict is "ai" or "human"
            # ai.confidence is the confidence score
            ai_report = result.get("report", {}).get("ai_generated", {})
            ai_confidence = ai_report.get("ai", {}).get("confidence", 0.0)

            return DetectionResult(
                ai_score=ai_confidence,
                raw_response=result,
            )


class RealityDefenderDetector(ImageDetector):
    """Reality Defender deepfake detection API."""

    name = "realitydefender"

    def __init__(self, api_key: str = None):
        self.api_key = api_key or config.REALITYDEFENDER_API_KEY
        self.api_base = "https://api.prd.realitydefender.xyz"
        self.max_poll_attempts = 60  # Max attempts to poll for results
        self.poll_interval = 10  # Seconds between polls

    async def detect_async(
        self,
        image_bytes: bytes,
        session: aiohttp.ClientSession,
        presigned_url: str = None,
    ) -> DetectionResult:
        """Detect if an image is AI-generated using Reality Defender API."""
        headers = {
            "X-API-KEY": self.api_key,
            "Content-Type": "application/json",
        }

        # Step 1: Get presigned URL
        presign_url = f"{self.api_base}/api/files/aws-presigned"
        async with session.post(
            presign_url,
            json={"fileName": "image.jpg"},
            headers=headers,
            timeout=aiohttp.ClientTimeout(total=30),
        ) as response:
            if response.status != 200:
                text = await response.text()
                raise RuntimeError(f"Reality Defender presign error: {text}")
            presign_result = await response.json()

        signed_url = presign_result.get("response", {}).get("signedUrl")
        request_id = presign_result.get("requestId")  # requestId is at top level

        if not signed_url or not request_id:
            raise RuntimeError(f"Invalid presign response: {presign_result}")

        # Step 2: Upload file to signed URL
        async with session.put(
            signed_url,
            data=image_bytes,
            timeout=aiohttp.ClientTimeout(total=60),
        ) as response:
            if response.status not in (200, 201):
                text = await response.text()
                raise RuntimeError(f"Reality Defender upload error: {text}")

        # Step 3: Poll for results
        result_url = f"{self.api_base}/api/media/users/{request_id}"
        for attempt in range(self.max_poll_attempts):
            await asyncio.sleep(self.poll_interval)

            async with session.get(
                result_url,
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=30),
            ) as response:
                if response.status != 200:
                    continue  # Still processing

                result = await response.json()
                summary = result.get("resultsSummary", {})
                status = summary.get("status")

                # Check if processing is complete
                if status in (
                    "AUTHENTIC",
                    "FAKE",
                    "SUSPICIOUS",
                    "NOT_APPLICABLE",
                    "UNABLE_TO_EVALUATE",
                ):
                    # Extract score (0-100 range, convert to 0-1)
                    final_score = summary.get("metadata", {}).get("finalScore", 0)
                    ai_score = final_score / 100.0

                    return DetectionResult(
                        ai_score=ai_score,
                        raw_response=result,
                    )

        raise RuntimeError(
            f"Reality Defender timeout waiting for results (request_id={request_id})"
        )


class HiveDetector(ImageDetector):
    """Hive AI detection API."""

    name = "hive"
    requires_url = True  # Hive needs a presigned URL, not raw bytes

    def __init__(self, api_key: str = None):
        self.api_key = api_key or config.HIVE_API_KEY
        self.api_url = "https://api.thehive.ai/api/v2/task/sync"

    async def detect_async(
        self,
        image_bytes: bytes,
        session: aiohttp.ClientSession,
        presigned_url: str = None,
    ) -> DetectionResult:
        """Detect if an image is AI-generated using Hive API."""
        if not presigned_url:
            raise RuntimeError("Hive detector requires a presigned URL")

        headers = {
            "accept": "application/json",
            "authorization": f"token {self.api_key}",
        }
        payload = {"url": presigned_url}

        async with session.post(
            self.api_url,
            headers=headers,
            data=payload,
            timeout=aiohttp.ClientTimeout(total=60),
        ) as response:
            result = await response.json()

            if response.status != 200:
                raise RuntimeError(f"Hive API error: {result}")

            # Extract AI score from response
            # Look for ai_generated class in the output
            try:
                output = result["status"][0]["response"]["output"][0]["classes"]
                ai_score = 0.0
                for cls in output:
                    if cls["class"] == "ai_generated":
                        ai_score = cls["score"]
                        break
            except (KeyError, IndexError) as e:
                raise RuntimeError(f"Unexpected Hive response format: {e}")

            return DetectionResult(
                ai_score=ai_score,
                raw_response=result,
            )


class TruthScanDetector(ImageDetector):
    """TruthScan AI detection API."""

    name = "truthscan"

    def __init__(
        self,
        api_secret: str = None,
    ):
        self.api_secret = api_secret or config.TRUTHSCAN_API_SECRET
        self.api_url = "https://detect-image.truthscan.com"
        self.detect_url = "https://detect-image.truthscan.com/detect"
        self.query_url = "https://detect-image.truthscan.com/query"
        self.content_url = "https://ai-image-detector-prod.nyc3.digitaloceanspaces.com/"
        self.max_retries = 30
        self.retry_delay = 4  # seconds

    async def get_presigned_url(self, session: aiohttp.ClientSession):
        """Step 1: Get a presigned URL for uploading the image.

        Returns the presigned URL response dict (not stored on self to avoid race conditions).
        """
        url = f"{self.api_url}/get-presigned-url"
        headers = {"apikey": self.api_secret}
        params = {"file_name": "tmp_image.jpg"}

        async with session.get(url, headers=headers, params=params) as response:
            response.raise_for_status()
            return await response.json()

    async def detect_async(
        self,
        image_bytes: bytes,
        session: aiohttp.ClientSession,
        presigned_url: str = None,
    ) -> DetectionResult:
        """Detect if an image is AI-generated using TruthScan API."""

        # Step 1: Get a presigned URL for uploading the image
        # Use local variable to avoid race conditions in concurrent batches
        presigned_url_response = await self.get_presigned_url(session)

        # Step 2: Upload image to presigned URL
        upload_headers = {"Content-Type": "image/jpeg", "x-amz-acl": "private"}
        async with session.put(
            presigned_url_response.get("presigned_url"),
            data=image_bytes,
            headers=upload_headers,
            timeout=aiohttp.ClientTimeout(total=60),
        ) as response:
            if response.status not in (200, 201):
                text = await response.text()
                raise RuntimeError(
                    f"TruthScan upload error ({response.status}): {text}"
                )

        # Step 3: Submit for detection
        detect_headers = {
            "accept": "application/json",
            "Content-Type": "application/json",
        }
        json_data = {
            "key": self.api_secret,
            "url": f"{self.content_url}{presigned_url_response.get('file_path')}",
            "generate_preview": False,
        }

        async with session.post(
            self.detect_url,
            json=json_data,
            headers=detect_headers,
            timeout=aiohttp.ClientTimeout(total=60),
        ) as response:
            result = await response.json()
            if response.status != 200:
                raise RuntimeError(f"TruthScan detect API error: {result}")
            if "error" in result:
                raise RuntimeError(f"TruthScan detect error: {result['error']}")

        image_id = result.get("id")
        if not image_id:
            raise RuntimeError(f"TruthScan detect returned no id: {result}")

        # Step 4: Poll for results
        last_error = None
        for attempt in range(self.max_retries):
            try:
                async with session.post(
                    self.query_url,
                    json={"id": image_id},
                    headers=detect_headers,
                    timeout=aiohttp.ClientTimeout(total=60),
                ) as response:
                    result = await response.json()

                    if response.status == 200 and result.get("status") == "done":
                        # Extract score from result_details
                        ai_score = result.get("result") / 100.0

                        return DetectionResult(
                            ai_score=ai_score,
                            raw_response=result,
                        )
                    last_error = f"TruthScan query pending: {result}"
            except Exception as e:
                last_error = str(e)

            if attempt < self.max_retries - 1:
                await asyncio.sleep(self.retry_delay)

        raise RuntimeError(last_error or "TruthScan query API failed after retries")


def _strip_metadata(image_bytes: bytes) -> bytes:
    """Strip all metadata (C2PA, EXIF, XMP) by re-encoding through PIL."""
    img = Image.open(io.BytesIO(image_bytes))
    output = io.BytesIO()
    is_png = image_bytes[:8] == b"\x89PNG\r\n\x1a\n"
    if is_png:
        img.save(output, format="PNG")
    else:
        img.save(output, format="JPEG", quality=100, subsampling=0)
    return output.getvalue()


class TruthScanNoC2PADetector(TruthScanDetector):
    """TruthScan with C2PA/metadata stripped via re-encoding."""

    name = "truthscan-noc2pa"

    async def detect_async(
        self,
        image_bytes: bytes,
        session: aiohttp.ClientSession,
        presigned_url: str = None,
    ) -> DetectionResult:
        image_bytes = _strip_metadata(image_bytes)
        return await super().detect_async(image_bytes, session, presigned_url)


class ResembleDetector(ImageDetector):
    """Resemble AI deepfake detection API."""

    name = "resemble"
    requires_url = True  # Resemble needs a URL to the image

    def __init__(self, api_key: str = None):
        self.api_key = api_key or config.RESEMBLE_API_KEY
        self.api_url = "https://app.resemble.ai/api/v2/detect"
        self.max_poll_attempts = 60  # Max attempts to poll for results
        self.poll_interval = 2  # Seconds between polls

    async def detect_async(
        self,
        image_bytes: bytes,
        session: aiohttp.ClientSession,
        presigned_url: str = None,
    ) -> DetectionResult:
        """Detect if an image is AI-generated using Resemble API."""
        if not presigned_url:
            raise RuntimeError("Resemble detector requires a presigned URL")

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        # Step 1: Submit for detection
        payload = {"url": presigned_url}
        async with session.post(
            self.api_url,
            json=payload,
            headers=headers,
            timeout=aiohttp.ClientTimeout(total=60),
        ) as response:
            result = await response.json()

            if response.status != 200 or not result.get("success"):
                raise RuntimeError(f"Resemble API error: {result}")

            uuid = result.get("item", {}).get("uuid")
            if not uuid:
                raise RuntimeError(f"Resemble API returned no UUID: {result}")

        # Step 2: Poll for results
        result_url = f"{self.api_url}/{uuid}"
        for attempt in range(self.max_poll_attempts):
            await asyncio.sleep(self.poll_interval)

            async with session.get(
                result_url,
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=30),
            ) as response:
                if response.status != 200:
                    continue  # Still processing

                result = await response.json()
                if not result.get("success"):
                    continue

                item = result.get("item", {})
                status = item.get("status")

                if status == "completed":
                    # Extract score from image_metrics
                    # Score is 0-1 where higher = more likely AI/fake
                    image_metrics = item.get("image_metrics", {})
                    ai_score = image_metrics.get("score", 0.0)

                    return DetectionResult(
                        ai_score=ai_score,
                        raw_response=result,
                    )
                elif status == "failed":
                    raise RuntimeError(f"Resemble detection failed: {result}")

        raise RuntimeError(f"Resemble timeout waiting for results (uuid={uuid})")


class WinstonDetector(ImageDetector):
    """Winston AI image detection API."""

    name = "winston"
    requires_url = True  # Winston needs a URL to the image
    # Skip products category (API issues)
    skip_categories = ["products"]

    MIN_DIM = 256
    MAX_DIM = 4096

    def __init__(self, api_key: str = None, rescale: bool = False):
        self.api_key = api_key or config.WINSTON_API_KEY
        self.api_url = "https://api.gowinston.ai/v2/image-detection"
        self.rescale = rescale

    def _rescale_image_bytes(self, image_bytes: bytes, target_size: tuple) -> bytes:
        """Rescale image to target (width, height), return new bytes."""
        img = Image.open(io.BytesIO(image_bytes))
        img = img.resize(target_size, Image.LANCZOS)
        output = io.BytesIO()
        is_png = image_bytes[:8] == b"\x89PNG\r\n\x1a\n"
        if is_png:
            img.save(output, format="PNG")
        else:
            img.save(output, format="JPEG", quality=95)
        return output.getvalue()

    def _upload_temp_s3(self, image_bytes: bytes, suffix: str = "") -> str:
        """Upload bytes to temp/ in S3, return presigned URL."""
        import hashlib
        import time

        s3_client = boto3.client("s3", region_name=config.S3_REGION)
        hash_prefix = hashlib.md5(image_bytes[:1024]).hexdigest()[:8]
        key = f"temp/winston_{hash_prefix}_{int(time.time())}{suffix}"
        is_png = image_bytes[:8] == b"\x89PNG\r\n\x1a\n"
        content_type = "image/png" if is_png else "image/jpeg"

        s3_client.put_object(
            Bucket=config.S3_BUCKET,
            Key=key,
            Body=image_bytes,
            ContentType=content_type,
        )
        return s3_client.generate_presigned_url(
            "get_object",
            Params={"Bucket": config.S3_BUCKET, "Key": key},
            ExpiresIn=300,
        )

    async def _call_api(self, session, url):
        """Call Winston API, return (status, result_dict)."""
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        async with session.post(
            self.api_url,
            json={"url": url},
            headers=headers,
            timeout=aiohttp.ClientTimeout(total=60),
        ) as response:
            return response.status, await response.json()

    def _compute_rescale_size(self, width: int, height: int) -> tuple:
        """Compute target size to fit within MIN_DIM..MAX_DIM, preserving aspect ratio.

        Returns (new_width, new_height) or None if no rescale needed.
        """
        if (
            width >= self.MIN_DIM
            and height >= self.MIN_DIM
            and width <= self.MAX_DIM
            and height <= self.MAX_DIM
        ):
            return None

        if width < self.MIN_DIM or height < self.MIN_DIM:
            # Upscale: make the smaller dimension exactly MIN_DIM
            scale = max(self.MIN_DIM / width, self.MIN_DIM / height)
            return (round(width * scale), round(height * scale))

        return None

    async def detect_async(
        self,
        image_bytes: bytes,
        session: aiohttp.ClientSession,
        presigned_url: str = None,
    ) -> DetectionResult:
        """Detect if an image is AI-generated using Winston API."""
        if not presigned_url:
            raise RuntimeError("Winston detector requires a presigned URL")

        metadata = None
        url = presigned_url

        # Proactively rescale if dimensions are out of range
        if self.rescale and image_bytes:
            img = Image.open(io.BytesIO(image_bytes))
            target = self._compute_rescale_size(img.width, img.height)
            if target:
                new_w, new_h = target
                print(f"  Rescaling {img.width}x{img.height} -> {new_w}x{new_h}")
                loop = asyncio.get_event_loop()
                rescaled = self._rescale_image_bytes(image_bytes, (new_w, new_h))
                url = await loop.run_in_executor(
                    None, self._upload_temp_s3, rescaled, "_rescaled"
                )
                metadata = {"rescale": f"{new_w}x{new_h}"}

        status, result = await self._call_api(session, url)

        if status != 200:
            raise RuntimeError(f"Winston API error: {result}")

        ai_score = result.get("ai_probability", 0.0)

        return DetectionResult(
            ai_score=ai_score,
            raw_response=result,
            metadata=metadata,
        )


def _compress_image_lossless(
    image_bytes: bytes, compress: bool = False
) -> Tuple[bytes, str, str]:
    """Return (image_bytes, filename, content_type), optionally with lossless PNG compression.

    For PNG with compress=True: Re-save with maximum compression (compress_level=9).
    For JPEG or compress=False: Keep as-is.
    """
    is_png = image_bytes[:8] == b"\x89PNG\r\n\x1a\n"

    if is_png:
        if compress:
            img = Image.open(io.BytesIO(image_bytes))
            output = io.BytesIO()
            img.save(output, format="PNG", compress_level=9, optimize=True)
            compressed = output.getvalue()
            return compressed, "image.png", "image/png"
        return image_bytes, "image.png", "image/png"
    else:
        return image_bytes, "image.jpg", "image/jpeg"


class IlluminartyDetector(ImageDetector):
    """Illuminarty AI image classification API."""

    name = "illuminarty"
    requires_url = False  # Uses file upload
    # Skip seedream models (API issues with these images)
    skip_models = []

    RESCALE_FACTORS = [0.75, 0.5, 0.33]

    def __init__(
        self, api_key: str = None, compress: bool = False, rescale: bool = False
    ):
        self.api_key = api_key or config.ILLUMINARTY_API_KEY
        self.api_url = "https://api.illuminarty.ai/v1/image/classify"
        self.compress = compress
        self.rescale = rescale

    def _rescale_image(
        self, image_bytes: bytes, factor: float
    ) -> Tuple[bytes, str, str]:
        """Rescale image by factor, returning (bytes, filename, content_type)."""
        img = Image.open(io.BytesIO(image_bytes))
        new_w = int(img.width * factor)
        new_h = int(img.height * factor)
        img = img.resize((new_w, new_h), Image.LANCZOS)
        output = io.BytesIO()
        is_png = image_bytes[:8] == b"\x89PNG\r\n\x1a\n"
        if is_png:
            img.save(output, format="PNG")
            return output.getvalue(), "image.png", "image/png"
        else:
            img.save(output, format="JPEG", quality=95)
            return output.getvalue(), "image.jpg", "image/jpeg"

    async def _submit(self, session, image_bytes, filename, content_type):
        """Submit image to Illuminarty API, returning (response_status, result_dict)."""
        form = aiohttp.FormData()
        form.add_field(
            "file", image_bytes, filename=filename, content_type=content_type
        )
        headers = {"X-API-Key": self.api_key}
        async with session.post(
            self.api_url,
            data=form,
            headers=headers,
            timeout=aiohttp.ClientTimeout(total=60),
        ) as response:
            text = await response.text()
            print(f"Illuminarty API response: `{text}` {response.status}")
            if not text:
                return response.status, None
            return response.status, json.loads(text)

    async def detect_async(
        self,
        image_bytes: bytes,
        session: aiohttp.ClientSession,
        presigned_url: str = None,
    ) -> DetectionResult:
        """Detect if an image is AI-generated using Illuminarty API."""
        # Compress image losslessly before upload
        compressed_bytes, filename, content_type = _compress_image_lossless(
            image_bytes, compress=self.compress
        )

        status, result = await self._submit(
            session, compressed_bytes, filename, content_type
        )

        # Retry with rescaled image on 413 (payload too large)
        rescale_factor = None
        if status == 413 and self.rescale:
            for factor in self.RESCALE_FACTORS:
                print(f"  413 too large, retrying at {factor:.0%} scale")
                scaled_bytes, filename, content_type = self._rescale_image(
                    image_bytes, factor
                )
                status, result = await self._submit(
                    session, scaled_bytes, filename, content_type
                )
                if status != 413:
                    rescale_factor = factor
                    break

        if status != 200:
            raise RuntimeError(f"Illuminarty API error: {result}")

        ai_score = result.get("data", {}).get("probability")

        metadata = None
        if rescale_factor is not None:
            metadata = {"rescale_factor": rescale_factor}

        return DetectionResult(
            ai_score=ai_score,
            raw_response=result,
            metadata=metadata,
        )


class InazaDetector(ImageDetector):
    """Inaza fraud detection API for images."""

    name = "inaza"
    requires_url = False  # Uses file upload

    def __init__(self, api_key: str = None):
        self.api_key = api_key or getattr(config, "INAZA_API_KEY", None)
        if not self.api_key:
            raise ValueError("Inaza API key not configured")
        self.api_url = "https://des.inaza.com/v1/fraud/multi-modal/image"

    async def detect_async(
        self,
        image_bytes: bytes,
        session: aiohttp.ClientSession,
        presigned_url: str = None,
    ) -> DetectionResult:
        """Detect if an image is fraudulent/AI-generated using Inaza API."""
        # Prepare multipart form data
        form = aiohttp.FormData()
        form.add_field(
            "files",
            image_bytes,
            filename="image.jpg",
            content_type="image/jpeg",
        )

        headers = {"x-api-key": self.api_key}

        async with session.post(
            self.api_url,
            data=form,
            headers=headers,
            timeout=aiohttp.ClientTimeout(total=60),
        ) as response:
            result = await response.json()

            if response.status != 200:
                raise RuntimeError(f"Inaza API error: {result}")

            # Inaza returns overall_risk_score (0-1) for fraud likelihood
            # Also check findings for ai_detected flags
            ai_score = result.get("overall_risk_score", 0.0)

            # Optionally boost score if AI is detected in findings
            findings = result.get("findings", [])
            for finding in findings:
                if finding.get("ai_detected"):
                    # If any finding detects AI, use higher of risk score or 0.8
                    ai_score = max(ai_score, 0.8)
                    break

            return DetectionResult(
                ai_score=ai_score,
                raw_response=result,
            )


# Registry of available detectors
DETECTORS = {
    "veriflied": VerifliedDetector,
    "sightengine": SightEngineDetector,
    "aiornot": AIorNotDetector,
    "realitydefender": RealityDefenderDetector,
    "hive": HiveDetector,
    "truthscan": TruthScanDetector,
    "truthscan-noc2pa": TruthScanNoC2PADetector,
    "resemble": ResembleDetector,
    "winston": WinstonDetector,
    "illuminarty": IlluminartyDetector,
    "inaza": InazaDetector,
}


def get_detector(name: str, **kwargs) -> ImageDetector:
    """Get a detector instance by name."""
    if name not in DETECTORS:
        raise ValueError(
            f"Unknown detector: {name}. Available: {list(DETECTORS.keys())}"
        )
    return DETECTORS[name](**kwargs)


async def detect_image_async(
    image_record: dict,
    image_type: str,  # 'base' or 'generated'
    detector: ImageDetector,
    s3_client,
    session: aiohttp.ClientSession,
    dry_run: bool = False,
) -> Optional[float]:
    """Detect a single image asynchronously.

    Returns the AI score, or None on failure.
    """
    # Determine S3 path based on image type
    if image_type == "generated":
        s3_path = image_record.get("s3_path")
        # For generated images, use composite key
        image_id = f"{image_record['base_image_id']}/{image_record['generator']}/{image_record['model']}"
    else:
        s3_path = image_record.get("s3_processed_path")
        image_id = image_record["id"]

    if not s3_path:
        return None

    # Parse S3 path
    if s3_path.startswith("s3://"):
        parts = s3_path.replace("s3://", "").split("/", 1)
        bucket = parts[0]
        key = parts[1]
    else:
        bucket = config.S3_BUCKET
        key = s3_path.lstrip("/")
        if key.startswith("data/"):
            key = key[5:]

    if dry_run:
        return 0.5  # Placeholder

    loop = asyncio.get_event_loop()
    image_bytes = None
    presigned_url = None

    needs_bytes = not detector.requires_url or getattr(detector, "rescale", False)
    needs_url = detector.requires_url

    if needs_url:
        # Generate presigned URL for detectors that need it (e.g., Hive)
        try:
            presigned_url = await loop.run_in_executor(
                None,
                lambda: s3_client.generate_presigned_url(
                    "get_object",
                    Params={"Bucket": bucket, "Key": key},
                    ExpiresIn=300,
                ),
            )
        except Exception as e:
            print(f"  [{image_id}] Presigned URL failed: {e}")
            return None

    if needs_bytes:
        # Download from S3 (run in thread pool)
        try:
            response = await loop.run_in_executor(
                None, lambda: s3_client.get_object(Bucket=bucket, Key=key)
            )
            image_bytes = response["Body"].read()
        except Exception as e:
            print(f"  [{image_id}] Download failed: {e}")
            return None

    # Run detection
    try:
        result = await detector.detect_async(
            image_bytes, session, presigned_url=presigned_url
        )
    except Exception as e:
        print(f"  [{image_id}] Detection failed: {e}")
        return None

    # Store result in DB
    image_ref_id = image_record.get("image_ref_id")
    if image_ref_id is None:
        print(f"  [{image_id}] Warning: No image_ref_id, skipping DB storage")
        return result.ai_score

    storage.insert_detection_result(
        image_ref_id=image_ref_id,
        detector=detector.name,
        ai_score=result.ai_score,
        raw_response=result.raw_response,
        metadata=result.metadata,
    )

    return result.ai_score


async def detect_batch_async(
    images: list,
    image_type: str,
    detector: ImageDetector,
    s3_client,
    session: aiohttp.ClientSession,
    dry_run: bool = False,
) -> tuple:
    """Detect a batch of images concurrently."""
    tasks = [
        detect_image_async(img, image_type, detector, s3_client, session, dry_run)
        for img in images
    ]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    success = 0
    failed = 0
    scores = []

    for img, result in zip(images, results):
        if image_type == "generated":
            img_id = f"{img['base_image_id']}/{img['generator']}"
        else:
            img_id = img["id"]

        if isinstance(result, Exception):
            print(f"  [{img_id}] Error: {result}")
            failed += 1
        elif result is not None:
            print(f"  [{img_id}] AI score: {result:.2%}")
            success += 1
            scores.append(result)
        else:
            print(f"  [{img_id}] FAILED")
            failed += 1

    return success, failed, scores


async def detect_all_async(
    detector_name: str,
    image_type: str = "generated",
    category: str = None,
    model: str = None,
    limit: int = None,
    dry_run: bool = False,
    concurrency: int = 5,
    random_order: bool = False,
    group: int = None,
    compress: bool = False,
    rescale: bool = False,
):
    """Detect all images of a given type with parallel execution."""
    kwargs = {}
    if compress:
        kwargs["compress"] = True
    if rescale:
        kwargs["rescale"] = True
    detector = get_detector(detector_name, **kwargs)
    s3_client = boto3.client("s3", region_name=config.S3_REGION)

    # Get images without detection results for this detector
    images = storage.get_images_without_detection(
        detector=detector.name,
        image_type=image_type,
        category=category,
        model=model,
        random_order=random_order,
        group=group,
    )

    # Filter out skipped models for this detector
    skip_models = getattr(detector, "skip_models", None)
    if skip_models and image_type == "generated":
        original_count = len(images)
        images = [img for img in images if img.get("model") not in skip_models]
        if len(images) < original_count:
            print(
                f"Skipping {original_count - len(images)} images from models: {skip_models}"
            )

    # Filter out skipped categories for this detector
    skip_categories = getattr(detector, "skip_categories", None)
    if skip_categories:
        original_count = len(images)
        images = [img for img in images if img.get("category") not in skip_categories]
        if len(images) < original_count:
            print(
                f"Skipping {original_count - len(images)} images from categories: {skip_categories}"
            )

    if limit:
        images = images[:limit]

    print(
        f"Detecting {len(images)} {image_type} images with {detector.name} (concurrency={concurrency})"
    )
    print(f"{'=' * 60}")

    total_success = 0
    total_failed = 0
    all_scores = []
    active = 0
    completed = 0
    total = len(images)

    stop_requested = False
    original_handler = signal.getsignal(signal.SIGINT)

    def handle_sigint(sig, frame):
        nonlocal stop_requested
        if stop_requested:
            print("\nForce stopping...")
            signal.signal(signal.SIGINT, original_handler)
            raise KeyboardInterrupt
        stop_requested = True
        print("\nCtrl-C received, finishing active tasks...")

    signal.signal(signal.SIGINT, handle_sigint)

    sem = asyncio.Semaphore(concurrency)
    start_time = time.time()

    async def process_one(img):
        nonlocal total_success, total_failed, active, completed
        async with sem:
            if stop_requested:
                return
            active += 1
            if image_type == "generated":
                img_id = f"{img['base_image_id']}/{img['generator']}"
            else:
                img_id = img["id"]
            try:
                score = await detect_image_async(
                    img, image_type, detector, s3_client, session, dry_run
                )
                if score is not None:
                    total_success += 1
                    all_scores.append(score)
                    print(f"  [{img_id}] AI score: {score:.2%}")
                else:
                    total_failed += 1
            except Exception as e:
                total_failed += 1
                print(f"  [{img_id}] Error: {e}")
            finally:
                active -= 1
                completed += 1

    async def print_progress():
        while completed < total and not stop_requested:
            await asyncio.sleep(10)
            elapsed = time.time() - start_time
            rate = completed / elapsed if elapsed > 0 else 0
            remaining = total - completed
            eta = remaining / rate if rate > 0 else 0
            print(
                f"\n  === {completed}/{total} done, "
                f"{active} active, {elapsed:.0f}s elapsed, "
                f"{rate:.1f}/s, ~{eta:.0f}s remaining ===\n"
            )

    try:
        async with aiohttp.ClientSession() as session:
            progress_task = asyncio.create_task(print_progress())
            tasks = [asyncio.create_task(process_one(img)) for img in images]
            await asyncio.gather(*tasks)
            progress_task.cancel()
            try:
                await progress_task
            except asyncio.CancelledError:
                pass
    finally:
        signal.signal(signal.SIGINT, original_handler)

    elapsed = time.time() - start_time
    print(f"\n{'=' * 60}")
    print(f"Done! Success: {total_success}, Failed: {total_failed}, Time: {elapsed:.0f}s")

    if all_scores:
        avg_score = sum(all_scores) / len(all_scores)
        print(f"Average AI score: {avg_score:.2%}")
        print(f"Min: {min(all_scores):.2%}, Max: {max(all_scores):.2%}")


def detect_all(
    detector_name: str,
    image_type: str = "generated",
    category: str = None,
    model: str = None,
    limit: int = None,
    dry_run: bool = False,
    concurrency: int = 5,
    random_order: bool = False,
    group: int = None,
    compress: bool = False,
    rescale: bool = False,
):
    """Detect all images of a given type with parallel execution."""
    asyncio.run(
        detect_all_async(
            detector_name=detector_name,
            image_type=image_type,
            category=category,
            model=model,
            limit=limit,
            dry_run=dry_run,
            concurrency=concurrency,
            random_order=random_order,
            group=group,
            compress=compress,
            rescale=rescale,
        )
    )


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Detect AI-generated images")
    parser.add_argument(
        "--detector", "-d", required=True, choices=list(DETECTORS.keys())
    )
    parser.add_argument(
        "--type",
        "-t",
        default="generated",
        choices=["base", "generated"],
        help="Type of images to detect (default: generated)",
    )
    parser.add_argument("--category", "-c", help="Process only this category")
    parser.add_argument(
        "--model", "-m", help="Process only this model (for generated images)"
    )
    parser.add_argument(
        "--limit", "-l", type=int, help="Limit number of images to process"
    )
    parser.add_argument(
        "--dry-run", "-n", action="store_true", help="Don't actually process"
    )
    parser.add_argument(
        "--concurrency",
        "-p",
        type=int,
        default=5,
        help="Number of parallel requests (default: 5)",
    )
    parser.add_argument(
        "--random", "-r", action="store_true", help="Process images in random order"
    )
    parser.add_argument(
        "--group",
        "-g",
        type=int,
        default=None,
        help="Only process images in this group (0, 1, 2, etc.)",
    )
    parser.add_argument(
        "--compress",
        action="store_true",
        help="Losslessly compress PNG images before upload (Illuminarty only)",
    )
    parser.add_argument(
        "--rescale",
        action="store_true",
        help="Auto-rescale images on 413 too-large errors (Illuminarty only)",
    )

    args = parser.parse_args()

    detect_all(
        detector_name=args.detector,
        image_type=args.type,
        category=args.category,
        model=args.model,
        limit=args.limit,
        dry_run=args.dry_run,
        concurrency=args.concurrency,
        random_order=args.random,
        group=args.group,
        compress=args.compress,
        rescale=args.rescale,
    )


if __name__ == "__main__":
    main()
