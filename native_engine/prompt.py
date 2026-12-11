"""Closed-vocabulary natural-language planning for offline composition."""

from dataclasses import dataclass
from functools import cache
import re
import unicodedata

from native_engine.components import COMPONENTS
from native_engine.engine import MATERIALS, catalog

RELATIONS = {
    "on top of": "on", "on": "on", "atop": "on", "with": "supports",
    "beside": "beside", "next to": "beside", "and": "beside",
    "to the left of": "left", "left of": "left", "to the right of": "right", "right of": "right",
    "in front of": "front", "behind": "behind", "attached to": "attached",
    "under": "under", "beneath": "under", "above": "above",
}
RELATION_PATTERN = re.compile(r"\s+(" + "|".join(sorted(RELATIONS, key=len, reverse=True)) + r")\s+")
COLORS = dict(red="#c44d40", blue="#406bb0", green="#4d8758", black="#272730",
              white="#ebe9df", gray="#80838a", grey="#80838a", brown="#885e43",
              yellow="#e1b63f", orange="#d9783b", purple="#8264ad", pink="#ca7399",
              tan="#c6a279", teal="#428e91")
SURFACES = dict(zip(MATERIALS, MATERIALS, strict=True), wooden="wood", oak="wood",
                timber="wood", steel="metal", metallic="metal", iron="metal",
                granite="stone", porcelain="ceramic")
ALIASES = {
    "chair": "chair", "table": "table", "dining table": "table", "armchair": "armchair",
    "truck": "pickup", "pickup truck": "pickup", "cabin": "cabin", "lighthouse": "lighthouse",
    "helicopter": "helicopter", "pine tree": "pine", "pine": "pine", "cactus": "cactus",
    "mushroom": "mushroom", "crate": "crate", "lantern": "lantern", "treasure chest": "chest",
    "chest": "chest", "bench": "native-bench-5", "bookshelf": "native-shelves-4",
    "bookcase": "native-shelves-4", "desk": "native-desk-1", "stool": "native-stool-1",
    "bridge": "native-bridge-1", "tree": "native-tree-4", "rock": "native-rocks-1",
    "flower pot": "native-pot-2", "planter": "native-pot-3", "pot": "native-pot-2",
    "barrel": "native-barrel-3", "beacon": "native-beacon-1", "altar": "native-altar-5",
    "ball": "sphere", "pedestal": "platform", "board": "panel", "pillar": "post",
    "block": "box", "table lamp": "lamp", "gate": "native-gate-1",
}
SIZES = {"small": .65, "large": 1.4, "tiny": .45, "miniature": .45, "medium": 1.0}
ANGLE = re.compile(r"\brotated\s+(-?\d{1,3}(?:\.\d+)?)\s*(?:degrees?|deg)\b")
DIMENSION = re.compile(r"(?<!\w)(\d{1,2}(?:\.\d+)?)\s*(?:m|metres?|meters?)\s+(wide|tall|deep)\b")
SCALE = re.compile(r"\bscaled\s+(\d(?:\.\d+)?)\s*x\b")
WORDS = re.compile(r"\S+")
TRANSLATIONS = {
    "एक": "a", "ek": "a",
    "कुर्सी": "chair", "kursi": "chair", "मेज़": "table", "मेज": "table", "mez": "table",
    "गमला": "pot", "gamla": "pot", "पेड़": "tree", "ped": "tree",
    "बेंच": "bench", "दीपक": "lamp", "दीया": "lamp", "dabba": "box", "डिब्बा": "box",
    "पुल": "bridge", "पत्थर": "rock", "गोला": "sphere", "gola": "sphere",
    "लकड़ी की": "wooden", "लकड़ी का": "wooden", "lakdi ki": "wooden", "lakdi ka": "wooden",
    "धातु की": "metal", "धातु का": "metal", "dhaatu ka": "metal",
    "मिट्टी का": "ceramic", "mitti ka": "ceramic",
    "लाल": "red", "laal": "red", "lal": "red", "नीला": "blue", "नीली": "blue",
    "neela": "blue", "neeli": "blue", "हरा": "green", "हरी": "green", "hara": "green",
    "काला": "black", "काली": "black", "kaala": "black", "सफेद": "white",
    "सफ़ेद": "white", "safed": "white", "पीला": "yellow", "peela": "yellow",
    "छोटा": "small", "छोटी": "small", "chota": "small", "chhota": "small",
    "बड़ा": "large", "बड़ी": "large", "bada": "large", "badi": "large",
    "और": "and", "aur": "and", "मीटर": "m", "meter": "m",
    "चौड़ा": "wide", "chauda": "wide", "ऊँचा": "tall", "ऊंचा": "tall", "uncha": "tall",
    "गहरा": "deep", "gehra": "deep",
}
TRANSLATION_PATTERN = re.compile(r"(?<!\S)(?:" + "|".join(
    sorted(TRANSLATIONS, key=len, reverse=True)) + r")(?!\S)")
POSTPOSITIONS = {
    "पर": "on", "के ऊपर": "on", "par": "on", "ke upar": "on",
    "के नीचे": "under", "ke neeche": "under", "के पास": "beside", "ke paas": "beside",
    "के बगल में": "beside", "ke bagal mein": "beside",
}
POSTPOSITION_PATTERN = re.compile(r"\s+(" + "|".join(POSTPOSITIONS) + r")\s+")


class UnsupportedPrompt(ValueError):
    pass


@dataclass(frozen=True)
class Subject:
    asset_id: str
    color: str | None = None
    material: str | None = None
    scale: float = 1
    yaw: float = 0
    width: float | None = None
    height: float | None = None
    depth: float | None = None
    shape: str = "original"


@dataclass(frozen=True)
class CompositionPlan:
    objects: tuple[Subject, ...]
    relations: tuple[str, ...]
    seed: int = 0
    target_triangles: int | None = None


@cache
def names():
    names_by_phrase = {asset["name"].lower(): identifier for identifier, asset in catalog().items()}
    names_by_phrase.update({name: name for name in COMPONENTS})
    names_by_phrase.update(ALIASES)
    return re.compile(r"(?<!\w)(?:" + "|".join(re.escape(name) for name in
                      sorted(names_by_phrase, key=len, reverse=True)) + r")(?!\w)"), names_by_phrase


def parse_subject(phrase):
    matched_names, identifiers = names()
    match = matched_names.search(phrase)
    if not match:
        raise UnsupportedPrompt(f'Unknown object in "{phrase}". Use a catalog preset or a named component.')
    name = identifiers[match[0]]
    modifiers = f"{phrase[:match.start()]} {phrase[match.end():]}"
    options = {}

    def assign(key, value):
        if key in options:
            raise UnsupportedPrompt(f"Repeated {key} for one object.")
        options[key] = value

    for angle in ANGLE.finditer(modifiers):
        assign("yaw", float(angle[1]) % 360)
    modifiers = ANGLE.sub(" ", modifiers)
    for number, direction in DIMENSION.findall(modifiers):
        size = float(number)
        if not .05 <= size <= 50:
            raise UnsupportedPrompt("Dimensions must be between 0.05 and 50 metres.")
        assign({"wide": "width", "tall": "height", "deep": "depth"}[direction], size)
    modifiers = DIMENSION.sub(" ", modifiers)
    for number in SCALE.findall(modifiers):
        scale = float(number)
        if not .25 <= scale <= 3:
            raise UnsupportedPrompt("Scale must be between 0.25x and 3x.")
        assign("scale", scale)
    modifiers = SCALE.sub(" ", modifiers)
    for word in WORDS.findall(modifiers):
        if word in ("a", "an", "the"):
            continue
        if word in COLORS or re.fullmatch(r"#[a-f0-9]{6}", word):
            assign("color", COLORS.get(word, word))
        elif word in SURFACES:
            assign("material", SURFACES[word])
        elif word in SIZES:
            assign("scale", SIZES[word])
        elif word in ("tapered", "flared"):
            assign("shape", word)
        else:
            raise UnsupportedPrompt(f'Unsupported modifier "{word}" for "{match[0]}".')
    return Subject(name, **options)


def parse_prompt(text, seed=0, target_triangles=None):
    text = " ".join(unicodedata.normalize("NFC", text).casefold().strip().rstrip(".।!?").split())
    text = re.sub(r"\s+(?:बनाओ|बनाएँ|बनाइए|बना दो|banao|bana do)$", "", text)
    text = text.translate(str.maketrans("०१२३४५६७८९", "0123456789"))
    postposition = POSTPOSITION_PATTERN.split(text)
    if len(postposition) == 3 and not RELATION_PATTERN.search(text):
        reference, relation, subject = postposition
        text = f"{subject} {POSTPOSITIONS[relation]} {reference}"
    text = TRANSLATION_PATTERN.sub(lambda match: TRANSLATIONS[match[0]], text)
    text = re.sub(r",(?=\s+(?:" + "|".join(RELATIONS) + r")\s)", "", text)
    text = re.sub(r"^(?:please )?(?:(?:create|make|build|generate) )?", "", text, count=1)
    segments = RELATION_PATTERN.split(text)
    if len(segments) > 7:
        raise UnsupportedPrompt("Use up to four objects per composition.")
    objects = tuple(parse_subject(segment) for segment in segments[::2])
    return CompositionPlan(objects, tuple(RELATIONS[segment] for segment in segments[1::2]), seed, target_triangles)
