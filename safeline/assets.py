# -*- coding: utf-8 -*-
"""Bounded image-asset parsing for the safeline System One server.

Requests may carry images either as base64 strings inside JSON or as multipart
file uploads.  Asset references found in ``state``, ``instructions`` and
``criteria`` are replaced by unique internal markers; the markers are expanded
to the family-specific image placeholder when a prompt is rendered, preserving
the exact order in which the images must be passed to the processor.
"""
import base64
import binascii
import io
import json
import re
import warnings
from dataclasses import dataclass, field

from PIL import Image, ImageOps

MARKER_PREFIX = "\ue000safeline_image_"
MARKER_SUFFIX = "\ue001"
MAX_BODY_BYTES = 32 * 1024 * 1024
MAX_IMAGE_BYTES = 16 * 1024 * 1024
MAX_DECODED_PIXELS = 89_478_485
MAX_IMAGES = 16
MAX_OCCURRENCES = 64
MAX_REF_BYTES = 1024
MAX_TOTAL_REF_BYTES = 65536
_FORMATS = {
    "png": "PNG", "jpg": "JPEG", "jpeg": "JPEG", "webp": "WEBP", "gif": "GIF",
    "bmp": "BMP", "tif": "TIFF", "tiff": "TIFF", "webp": "WEBP", "mpo": "JPEG",
}


class AssetError(ValueError):
    """HTTP-mapped error raised for malformed or oversized image assets."""

    def __init__(self, message: str, status_code: int = 400):
        """Store a user-facing ``message`` and the HTTP ``status_code`` to return."""
        super().__init__(message)
        self.message = message
        self.status_code = status_code


@dataclass
class AssetImage:
    """A validated RGB image and its original processed byte count."""

    image: Image.Image
    processed_bytes: int


@dataclass
class AssetBundle:
    """Map internal markers to decoded images and expand markers in prompts."""

    markers: dict[str, AssetImage] = field(default_factory=dict)

    def render(self, text: str, placeholder: str) -> tuple[str, list[Image.Image]]:
        """Replace internal markers in ``text`` with ``placeholder``.

        Returns ``(rendered_text, images)`` where ``images`` follows the order
        of placeholders in the rendered prompt.  Unrelated text is untouched.
        """
        if not self.markers:
            return text, []
        pattern = re.compile("|".join(re.escape(marker) for marker in self.markers))
        chunks, images = [], []
        start = 0
        for match in pattern.finditer(text):
            if match.start() > start:
                chunks.append(text[start:match.start()])
            chunks.append(placeholder)
            images.append(self.markers[match.group()].image)
            start = match.end()
        if start < len(text):
            chunks.append(text[start:])
        return "".join(chunks), images

    def close(self) -> None:
        """Close every decoded PIL image held by the bundle."""
        for asset in self.markers.values():
            asset.image.close()


def _json_body(raw: bytes) -> dict:
    """Parse a bounded UTF-8 JSON object request body."""
    try:
        body = json.loads(raw.decode("utf-8"))
    except (ValueError, UnicodeError):
        raise AssetError("Malformed UTF-8 JSON request") from None
    if not isinstance(body, dict):
        raise AssetError("Request JSON must be an object")
    return body


async def read_request(req) -> tuple[dict, dict[str, tuple[bytes, str | None]]]:
    """Read a JSON or multipart request into ``(body, uploads)``.

    ``uploads`` maps multipart part names to ``(raw_bytes, content_type)``.
    Image uploads are validated by :func:`prepare_assets` after parsing.
    """
    media = req.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if media not in {"application/json", "multipart/form-data"}:
        raise AssetError("Use application/json or multipart/form-data", 415)
    length = req.headers.get("content-length")
    if length is not None:
        try:
            size = int(length)
        except ValueError:
            raise AssetError("Invalid Content-Length") from None
        if size < 0:
            raise AssetError("Invalid Content-Length")
        if size > MAX_BODY_BYTES:
            raise AssetError("Request body exceeds 32 MiB", 413)
    if media == "application/json":
        raw = bytearray()
        async for chunk in req.stream():
            if len(raw) + len(chunk) > MAX_BODY_BYTES:
                raise AssetError("Request body exceeds 32 MiB", 413)
            raw.extend(chunk)
        return _json_body(bytes(raw)), {}

    from starlette.datastructures import UploadFile

    parser = req.form()
    try:
        form = await parser
    except Exception:
        raise AssetError("Malformed multipart request") from None
    try:
        request_part = form.get("request")
        if request_part is None:
            raise AssetError("Multipart request requires a 'request' JSON field")
        if isinstance(request_part, UploadFile):
            request_raw = await request_part.read()
        else:
            request_raw = str(request_part).encode("utf-8")
        body = _json_body(request_raw)
        uploads: dict[str, tuple[bytes, str | None]] = {}
        for name, part in form.multi_items():
            if name == "request":
                continue
            if not isinstance(part, UploadFile):
                raise AssetError("Image parts must be file uploads")
            uploads[name] = (await part.read(), part.content_type)
        return body, uploads
    finally:
        await form.close()


def _decode_base64(value: object) -> bytes:
    """Decode a canonical standard base64 string, optionally with a data URL prefix."""
    if not isinstance(value, str):
        raise AssetError("data_base64 must be a string")
    if value.startswith("data:") and "," in value:
        value = value.split(",", 1)[1]
    if len(value) > 4 * ((MAX_IMAGE_BYTES + 2) // 3):
        raise AssetError("Image file exceeds 16 MiB", 413)
    try:
        raw = base64.b64decode(value, validate=True)
    except (ValueError, binascii.Error):
        raise AssetError("Invalid standard base64 image data") from None
    if base64.b64encode(raw).decode("ascii") != value:
        raise AssetError("Image base64 must use canonical alphabet and padding")
    if len(raw) > MAX_IMAGE_BYTES:
        raise AssetError("Image file exceeds 16 MiB", 413)
    return raw


def _prepare_image(raw: bytes, declared_format: str | None) -> AssetImage:
    """Validate raster image bytes and return an EXIF-corrected RGB image."""
    if len(raw) > MAX_IMAGE_BYTES:
        raise AssetError("Image file exceeds 16 MiB", 413)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(raw)) as source:
                actual = "JPEG" if source.format == "MPO" else source.format
                if actual not in set(_FORMATS.values()):
                    raise AssetError("Unsupported raster image format")
                if declared_format and _FORMATS.get(declared_format) != actual:
                    raise AssetError("Declared image format does not match image data")
                if source.width * source.height > MAX_DECODED_PIXELS:
                    raise AssetError("Decoded image exceeds the pixel memory budget", 413)
                source.verify()
            with Image.open(io.BytesIO(raw)) as source:
                source.seek(0)
                source.load()
                image = ImageOps.exif_transpose(source).convert("RGB")
            return AssetImage(image, len(raw))
    except AssetError:
        raise
    except Exception:
        raise AssetError("Invalid, truncated, or unsupported image data") from None


def prepare_assets(body: dict, uploads: dict[str, tuple[bytes, str | None]]) -> tuple[dict, AssetBundle]:
    """Validate image assets and replace references with internal markers.

    Asset references are matched only in string leaves of ``state`` and
    ``questions``; original keys and unrelated request fields are preserved.
    """
    if not isinstance(body, dict) or not isinstance(uploads, dict):
        raise AssetError("Request body and uploads must be objects")
    assets = body.get("assets", {})
    if not isinstance(assets, dict):
        raise AssetError("assets must be an object")
    if not assets:
        if uploads:
            raise AssetError("Every image upload must be referenced by one asset")
        return body, AssetBundle()
    if len(assets) > MAX_IMAGES:
        raise AssetError("At most 16 image assets are supported", 413)

    references: dict[str, str] = {}
    used_parts: set[str] = set()
    total_ref_bytes = 0
    for index, (ref, asset) in enumerate(assets.items()):
        size = len(ref.encode("utf-8"))
        if not ref.strip() or not 1 <= size <= MAX_REF_BYTES:
            raise AssetError("Asset references must be nonblank and at most 1024 UTF-8 bytes")
        total_ref_bytes += size
        if total_ref_bytes > MAX_TOTAL_REF_BYTES:
            raise AssetError("Total asset references exceed 65536 UTF-8 bytes")
        if not isinstance(asset, dict) or set(asset) - {"type", "format", "part", "data_base64"}:
            raise AssetError("Invalid image asset fields; URLs and paths are not supported")
        if "type" in asset and asset["type"] != "image":
            raise AssetError("Asset type must be image")
        fmt = asset.get("format")
        if "format" in asset and (not isinstance(fmt, str) or fmt.lower() not in _FORMATS):
            raise AssetError("Image format must name a supported raster image format")
        if "part" in asset:
            part = asset["part"]
            if not isinstance(part, str) or not part.strip() or part == "request":
                raise AssetError("Invalid image part name")
            if part not in uploads:
                raise AssetError("Image asset names a missing upload part")
            if part in used_parts:
                raise AssetError("Each upload part must belong to exactly one asset")
            used_parts.add(part)
        elif "data_base64" not in asset:
            raise AssetError("Image assets require part or data_base64")
        references[ref] = f"{MARKER_PREFIX}{index}{MARKER_SUFFIX}"
    if set(uploads) != used_parts:
        raise AssetError("Every image upload must be referenced by one asset")

    pattern = re.compile("|".join(re.escape(ref) for ref in sorted(references, key=len, reverse=True)))
    used_refs: set[str] = set()
    occurrences = 0

    def replace(ref: str) -> str:
        """Record a reference occurrence and return its internal marker."""
        nonlocal occurrences
        occurrences += 1
        if occurrences > MAX_OCCURRENCES:
            raise AssetError("At most 64 expanded image occurrences are supported", 413)
        used_refs.add(ref)
        return references[ref]

    def normalize(value):
        """Recursively replace asset references with internal markers in strings."""
        if isinstance(value, str):
            if value in references:
                return replace(value)
            return pattern.sub(lambda match: replace(match.group()), value)
        if isinstance(value, list):
            return [normalize(item) for item in value]
        if isinstance(value, dict):
            return {key: normalize(item) for key, item in value.items()}
        return value

    normalized = dict(body)
    if "state" in body:
        normalized["state"] = normalize(body["state"])
    if isinstance(body.get("questions"), dict):
        questions = {}
        for qid, question in body["questions"].items():
            if isinstance(question, dict):
                question = dict(question)
                for name in ("instructions", "criteria"):
                    if name in question:
                        question[name] = normalize(question[name])
            questions[qid] = question
        normalized["questions"] = questions
    if used_refs != set(assets):
        raise AssetError("Every image asset must occur in state, instructions, or criteria values")

    bundle = AssetBundle()
    try:
        decoded_pixels = 0
        for ref, asset in assets.items():
            if "part" in asset:
                raw, _ = uploads[asset["part"]]
            else:
                raw = _decode_base64(asset["data_base64"])
            fmt = asset.get("format")
            image = _prepare_image(raw, fmt.lower() if isinstance(fmt, str) else None)
            decoded_pixels += image.image.width * image.image.height
            if decoded_pixels > MAX_DECODED_PIXELS:
                raise AssetError("Image assets exceed the decoded pixel memory budget", 413)
            bundle.markers[references[ref]] = image
        return normalized, bundle
    except BaseException:
        bundle.close()
        raise
