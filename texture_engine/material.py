"""Generate bounded PBR map sets with explicit per-map provenance."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import re
import struct
from typing import Literal
import zlib

import numpy as np

from polygen_core import normalize_prompt
from texture_engine.engine import TextureProviderError
from texture_engine.providers import RemoteStableDiffusionProvider, TextureRequest
from texture_engine.validation import MAX_DIMENSION, PNG_SIGNATURE, TextureValidationError, validate_png

_BAND_ROWS = 64


@dataclass(frozen=True)
class MaterialMaps:
    width: int
    height: int
    base_color: bytes
    roughness: bytes
    metalness: bytes
    normal: bytes
    metallic_roughness: bytes
    base_color_source: Literal["procedural", "stable-diffusion"]

    @property
    def sources(self) -> dict[str, str]:
        return {
            "baseColor": self.base_color_source,
            "roughness": "procedural",
            "metalness": "procedural",
            "normal": "procedural",
        }

    def validate(self) -> None:
        _validate_size(self.width, self.height)
        if self.base_color_source not in ("procedural", "stable-diffusion"):
            raise TextureValidationError("Unknown base-color source.")
        if validate_png(self.base_color) != (self.width, self.height):
            raise TextureValidationError("Base-color dimensions must match the material.")
        for image in (self.roughness, self.metalness, self.normal, self.metallic_roughness):
            if validate_png(image) != (self.width, self.height) or image[25] != 2:
                raise TextureValidationError("PBR data maps must be matching RGB PNGs.")


@dataclass(frozen=True)
class _Surface:
    color: tuple[int, int, int]
    roughness: float
    metalness: int
    relief: float


_SURFACES = {
    "metal": _Surface((172, 177, 185), .32, 255, .12),
    "gold": _Surface((243, 190, 78), .28, 255, .10),
    "copper": _Surface((200, 117, 77), .34, 255, .13),
    "wood": _Surface((139, 91, 53), .64, 0, .37),
    "stone": _Surface((134, 132, 125), .82, 0, .50),
    "ceramic": _Surface((219, 211, 192), .29, 0, .12),
    "plastic": _Surface((113, 125, 145), .45, 0, .15),
}
_ALIASES = {
    "steel": "metal", "iron": "metal", "aluminum": "metal", "aluminium": "metal",
    "chrome": "metal", "oak": "wood", "walnut": "wood", "timber": "wood",
    "granite": "stone", "concrete": "stone", "rock": "stone", "porcelain": "ceramic",
}
_COLORS = {
    "blue": (55, 108, 185), "red": (175, 58, 45), "green": (63, 128, 77),
    "black": (35, 35, 38), "white": (230, 230, 224), "gray": (130, 130, 130),
    "grey": (130, 130, 130), "brown": (131, 83, 50), "yellow": (220, 178, 49),
}
_DEFAULT = _Surface((145, 138, 128), .55, 0, .23)


def _validate_size(width: int, height: int) -> None:
    if any(type(size) is not int or not 1 <= size <= MAX_DIMENSION for size in (width, height)):
        raise TextureValidationError("Material dimensions must be integers from 1 to 2048.")


def _profile(words: list[str]) -> tuple[str, _Surface]:
    names = (_ALIASES.get(word, word) for word in words)
    name = next((key for key in names if key in _SURFACES), "")
    surface = _SURFACES.get(name, _DEFAULT)
    color = next((_COLORS[word] for word in words if word in _COLORS), surface.color)
    roughness, relief = surface.roughness, surface.relief
    for word in words:
        if word in ("glossy", "polished", "smooth"):
            roughness, relief = .16, .08
        elif word in ("rough", "matte", "weathered"):
            roughness, relief = .83, .45
    return name, _Surface(color, roughness, surface.metalness, relief)


def _chunk(kind: bytes, payload: bytes) -> bytes:
    return (struct.pack(">I", len(payload)) + kind + payload
            + struct.pack(">I", zlib.crc32(kind + payload)))


class _PngEncoder:
    def __init__(self, width: int, height: int, *, srgb: bool = False):
        self._header = PNG_SIGNATURE + _chunk(
            b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0),
        )
        if srgb:
            self._header += _chunk(b"sRGB", b"\0")
        self._compressor = zlib.compressobj(3)
        self._payload = bytearray()

    def write(self, rgb: np.ndarray) -> None:
        height, width, _ = rgb.shape
        encoded = np.empty((height, width * 3 + 1), dtype=np.uint8)
        # Sub filtering reduces the size of smooth gradients and constant channels.
        encoded[:, 0] = 1
        encoded[:, 1:4] = rgb[:, 0]
        np.subtract(rgb[:, 1:], rgb[:, :-1], out=encoded[:, 4:].reshape(height, width - 1, 3))
        self._payload.extend(self._compressor.compress(encoded))

    def finish(self) -> bytes:
        self._payload.extend(self._compressor.flush())
        return self._header + _chunk(b"IDAT", bytes(self._payload)) + _chunk(b"IEND", b"")


def _encode(values: np.ndarray) -> np.ndarray:
    return np.rint(np.clip(values, 0, 255)).astype(np.uint8)


class MaterialEngine:
    """Build a tileable procedural material or pair SD base color with data maps."""

    def generate(
        self, prompt: str, *, width: int = 512, height: int = 512,
    ) -> MaterialMaps:
        _validate_size(width, height)
        return self._build(normalize_prompt(prompt), width, height, None)

    def generate_with_stable_diffusion(
        self, prompt: str, mesh_path: Path, provider: RemoteStableDiffusionProvider,
    ) -> MaterialMaps:
        prompt = normalize_prompt(prompt)
        request = TextureRequest(
            f"Flat material albedo, even lighting, no highlights or shadows. {prompt}",
            mesh_path,
        )
        try:
            png = provider.generate(request)
        except Exception as exc:
            raise TextureProviderError("Stable Diffusion base-color generation failed.") from exc
        width, height = validate_png(png)
        return self._build(prompt, width, height, png)

    def _build(self, prompt: str, width: int, height: int, base_color: bytes | None) -> MaterialMaps:
        canonical = prompt.casefold()
        name, surface = _profile(re.findall(r"[a-z]+", canonical))
        seed = sha256(canonical.encode("utf-8")).digest()
        # Evaluate periodic waves in the glTF UV convention, with V increasing
        # down the image. Keep pixel scratch allocations to one row band.
        x = (np.arange(width, dtype=np.float32) + .5) * (2 * np.pi / width)
        y = (np.arange(height, dtype=np.float32) + .5)[:, None] * (2 * np.pi / height)
        fx, fy = (13, 2) if name == "wood" else (5, 7)
        color = _PngEncoder(width, height, srgb=True) if base_color is None else None
        roughness_map = _PngEncoder(width, height)
        metalness_map = _PngEncoder(width, height)
        packed = _PngEncoder(width, height)
        normal = _PngEncoder(width, height)
        for start in range(0, height, _BAND_ROWS):
            rows = y[start:start + _BAND_ROWS]
            a = x * fx + rows * fy + seed[0] / 40
            b = x * 3 - rows * 4 + seed[1] / 40
            variation = .7 * np.sin(a) + .3 * np.sin(b)
            rgb = np.empty((len(rows), width, 3), dtype=np.uint8)
            if color is not None:
                for channel, value in enumerate(surface.color):
                    rgb[..., channel] = _encode(value + 25 * surface.relief * variation)
                color.write(rgb)

            roughness = _encode(255 * surface.roughness + 18 * surface.relief * variation)
            rgb[...] = roughness[..., None]
            roughness_map.write(rgb)
            rgb.fill(surface.metalness)
            metalness_map.write(rgb)
            rgb[..., 0] = 255
            rgb[..., 1] = roughness
            packed.write(rgb)

            # Negative height gradient in tangent space, with positive Z.
            a = np.cos(a) * (-.7 * surface.relief / max(fx, fy))
            b = np.cos(b) * (-.3 * surface.relief / max(fx, fy))
            nx = fx * a + 3 * b
            ny = fy * a - 4 * b
            inverse_length = 1 / np.sqrt(1 + nx * nx + ny * ny)
            rgb[..., 0] = _encode(127.5 * (1 + nx * inverse_length))
            rgb[..., 1] = _encode(127.5 * (1 + ny * inverse_length))
            rgb[..., 2] = _encode(127.5 * (1 + inverse_length))
            normal.write(rgb)

        source: Literal["procedural", "stable-diffusion"] = "stable-diffusion"
        if color is not None:
            base_color = color.finish()
            source = "procedural"
        assert base_color is not None
        return MaterialMaps(
            width, height, base_color, roughness_map.finish(), metalness_map.finish(),
            normal.finish(), packed.finish(), source,
        )
