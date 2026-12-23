"""Offline integration tests. Run with python -m unittest veriflied_test."""

import io
import unittest
from unittest.mock import patch

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from PIL import Image

import config
from detector import get_detector


class VerifliedTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        image = io.BytesIO()
        Image.new("RGB", (4, 3)).save(image, "PNG")
        self.image = image.getvalue()
        self.requests = []
        self.status = 200
        self.payload = {}
        app = web.Application()
        app.router.add_post("/customer/v1/predict", self.predict)
        self.client = TestClient(TestServer(app))
        await self.client.start_server()
        self.addAsyncCleanup(self.client.close)
        self.detector = get_detector("veriflied", api_key="fixture")
        self.detector.api_url = str(self.client.make_url("/customer/v1/predict"))

    async def predict(self, request):
        form = await request.post()
        image = form["image"]
        self.requests.append(
            (request.headers.get("X-API-Key"), image.content_type, image.file.read())
        )
        return web.json_response(self.payload, status=self.status)

    async def detect(self):
        return await self.detector.detect_async(self.image, self.client.session)

    async def test_original_bytes_and_score(self):
        for score, band in [(0, "REAL"), (18, "PROBABLY_REAL"), (100, "AI_GENERATED")]:
            display = {"score": score, "band": band}
            self.payload = {
                "predictions": [{"display": display, "metadata": {"extra": True}}],
                "remaining": 900,
            }
            result = await self.detect()
            self.assertEqual(self.requests[-1], ("fixture", "image/png", self.image))
            self.assertEqual(result.ai_score, score / 100)
            self.assertEqual(result.raw_response, {"display": display})

    async def test_failures_are_not_low_scores(self):
        for value in [None, "18", True, -1, 101, float("nan")]:
            self.payload = {"predictions": [
                {"display": {"score": value, "band": "REAL"}}
            ]}
            with self.assertRaises(ValueError):
                await self.detect()
        for item in [{}, {"error": "failed"}, {"display": {"band": "?", "score": 1}}]:
            self.payload = {"predictions": [item]}
            with self.assertRaises(ValueError):
                await self.detect()

    async def test_no_retry_or_error_body_disclosure(self):
        self.payload = {"error": "sensitive"}
        for n, status in enumerate([307, 401, 429, 503], 1):
            self.status = status
            with self.assertRaisesRegex(RuntimeError, f"HTTP {status}$"):
                await self.detect()
            self.assertEqual(len(self.requests), n)

    async def test_missing_key(self):
        with patch.object(config, "VERIFLIED_KEY", ""):
            with self.assertRaisesRegex(ValueError, "VERIFLIED_KEY"):
                get_detector("veriflied")
