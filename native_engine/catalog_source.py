"""Author the shared native and offline preview catalog. Run as a module."""

import json
from math import cos, pi, sin
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "frontend/src/assets/nativeCatalog.json"
WOOD, DARK, STEEL, GLASS = "#a66b45", "#303b50", "#8b9dac", "#8dd4eb"
CREAM, RED, GREEN, GOLD = "#ead9b9", "#c8584d", "#528359", "#e6b54f"
COLORS = (WOOD, RED, GREEN, STEEL, GOLD)


def box(x, y, z, w, h, d, color, tilt=0):
    return ("box", (w, h, d), (x, y, z), color, (0, 0, tilt))


def cylinder(x, y, z, top, bottom, height, color, sides=12, tilt=0):
    return ("cylinder", (top, bottom, height, sides), (x, y, z), color, (0, 0, tilt))


def cone(x, y, z, radius, height, color, sides=12):
    return ("cone", (radius, height, sides), (x, y, z), color)


def ball(x, y, z, radius, color, scale=(1, 1, 1)):
    return ("sphere", (radius, 12, 8), (x, y, z), color, (), scale)


def ring(x, y, z, radius, tube, color):
    return ("torus", (radius, tube, 8, 20), (x, y, z), color, (pi / 2, 0, 0))


def supports(width, depth, height, color):
    return [box(sx * width, height / 2, sz * depth, .13, height, .13, color)
            for sx in (-1, 1) for sz in (-1, 1)]


def bench(i, c):
    w = 1.25 + i * .27
    return supports(w / 2 - .13, .29, .59, DARK) + [
        box(0, .63, z, w, .13, .15, c) for z in (-.27, -.09, .09, .27)
    ] + [box(0, .82 + .17 * j, -.32, w, .12, .10, c) for j in range(i)] + [
        box(s * (w / 2 - .13), .69 + .08 * i, -.33, .1, .32 + .17 * i, .1, DARK)
        for s in (-1, 1)]


def shelves(i, c):
    height = 1 + .23 * i
    return [box(s * .53, height / 2, 0, .12, height, .52, c) for s in (-1, 1)] + [
        box(0, .07 + j * (height - .14) / (i + 1), 0, 1.04, .11, .52, c) for j in range(i + 2)
    ] + [box(0, height / 2, -.235, 1.05, height, .06, DARK)]


def stool(i, c):
    h, r = .47 + .13 * i, .35 + .032 * i
    if i % 2:
        legs = supports(r * .65, r * .65, h, WOOD)
    else:
        legs = [cylinder(0, h / 2, 0, .07, .13, h, STEEL),
                cylinder(0, .055, 0, r * .85, r * .9, .11, DARK)]
    return legs + [cylinder(0, h + .09, 0, r, r, .18, c, 8 + 2 * i)]


def desk(i, c):
    w = 1.3 + .24 * i
    return supports(w / 2 - .12, .35, .77, DARK) + [box(0, .85, 0, w, .16, .94, c)] + [
        box(w * .29, .7 - j * .15, 0, w * .28, .13, .79, c)
        for j in range(i + 1)]


def pavilion(i, c):
    sides = 4 + i
    return [cylinder(0, .075, 0, .99, 1.04, .15, CREAM, sides),
            cone(0, 1.5, 0, 1.08, .42 + .08 * i, c, sides)] + [
        cylinder(.76 * cos(t * 2 * pi / sides), .76, .76 * sin(t * 2 * pi / sides),
                 .055, .08, 1.33, WOOD, 8) for t in range(sides)]


def tower(i, c):
    h = .54 + .25 * i
    return [box(0, h, 0, .94, 2 * h, .84, c), box(0, h, .43, .22, .37, .05, DARK),
            box(0, 2 * h + .06, 0, 1.12, .16, 1.02, CREAM)] + [
        box(x, 2 * h + .19, z, .2, .23, .2, CREAM) for x in (-.46, 0, .46) for z in (-.39, .39)]


def house(i, c):
    w, h, d = 1.15 + .22 * i, .9 + .17 * i, .92 + .08 * i
    return [box(0, h / 2, 0, w, h, d, c), box(0, .28, d / 2, .26, .56, .05, WOOD)] + [
        box(s * w * .255, h + .19, 0, w * .61, .11, d + .24, DARK, -.55 * s)
        for s in (-1, 1)] + [
        box(x, .59 + .52 * story, d / 2, .19, .24, .065, GLASS)
        for x in (-w * .34, w * .34) for story in range(1 + i // 3)]


def bridge(i, c):
    spans = i + 2
    return [box(0, .58, 0, spans * .48 + .23, .15, .86, c)] + [
        box((j - spans / 2) * .48, .29, 0, .15, .58, .85, STEEL) for j in range(spans + 1)
    ] + [box(0, .86, s * .39, spans * .48 + .23, .095, .07, WOOD) for s in (-1, 1)]


def broadleaf(i, c):
    h = .8 + .15 * i
    return [cylinder(0, h / 2, 0, .084, .16, h, WOOD)] + [
        ball(.32 * cos(a * 2 * pi / (3 + i)), h + .06 + .07 * (a % 2),
             .32 * sin(a * 2 * pi / (3 + i)), .43 - .025 * i, c, (1, 1.23, .9))
        for a in range(3 + i)]


def rocks(i, c):
    return [ball((j - i / 2) * .36, .22 + .035 * (j % 2), .20 * sin(j), .36, c,
                 (1.23, .69 + .05 * j, .8)) for j in range(i + 1)]


def succulents(i, c):
    return [cylinder(0, .17, 0, .38, .26, .34, CREAM)] + [
        ball(.22 * cos(j * 2 * pi / (4 + i)), .56 + .06 * (j % 2),
             .22 * sin(j * 2 * pi / (4 + i)), .17, c, (.75, 1.7, .82)) for j in range(4 + i)]


def pot(i, c):
    r, h = .32 + .065 * i, .55 + .18 * i
    return [("vessel", (r, r * .69, h, .065, 8 + i * 2), (0, 0, 0), c),
            ring(0, h, 0, r * .96, .034, DARK)]


def barrel(i, c):
    r, h = .34 + .065 * i, .66 + .16 * i
    return [cylinder(0, h / 4, 0, r * 1.09, r * .87, h / 2, c),
            cylinder(0, h * .75, 0, r * .87, r * 1.09, h / 2, c)] + [
        ring(0, y * h, 0, r * (1.07 if y == .5 else .93), .066, STEEL)
        for y in ([.12, .88] if i % 2 else [.12, .5, .88])]


def bins(i, c):
    width, height = .67 + .19 * i, .41 + .12 * i
    return [box(0, height / 2, 0, width, height, .74, c),
            box(0, height + .07, 0, width + .12, .13, .85, DARK),
            box(0, height * .65, .39, width * .31, .14, .06, GOLD)] + [
        box((j - i / 2) * width / (i + 1), height / 2, .383, .05, height * .89, .055, STEEL)
        for j in range(i + 1)]


def beacon(i, c):
    h = .66 + .15 * i
    return [cylinder(0, .12, 0, .39, .46, .24, DARK),
            cylinder(0, h / 2, 0, .1, .18, h, STEEL),
            ball(0, h + .22, 0, .18 + .03 * i, c)] + [
        ring(0, h + .08 + .085 * j, 0, .21 + .018 * i, .025, GOLD)
        for j in range(i + 1)]


def altar(i, c):
    return [box(0, .1 + j * .2, 0, 1.42 - .15 * j, .2, 1.12 - .13 * j, c)
            for j in range(i + 2)] + [
        ball(0, .23 + (i + 2) * .2, 0, .20, GOLD, (.7, 1.4, .7))]


def gate(i, c):
    w, h = .9 + .19 * i, .97 + .16 * i
    return [box(s * w / 2, h / 2, 0, .19, h, .23, c) for s in (-1, 1)] + [
        box(0, h, 0, w + .36, .2, .28, c), box(0, h + .16, 0, .32, .18, .33, GOLD)
    ] + [box((j - i / 2) * .15, h * .32, 0, .065, h * .57, .10, DARK) for j in range(i + 1)]


FAMILIES = [
    ("bench", "Furniture", bench, ("Garden Seat", "Station Bench", "Porch Bench", "Deck Bench", "Park Slat Bench")),
    ("shelves", "Furniture", shelves, ("Bedside Shelf", "Console Shelf", "Pantry Rack", "Study Bookcase", "Archive Shelving")),
    ("stool", "Furniture", stool, ("Workshop Stool", "Kitchen Stool", "Cafe Pedestal", "Counter Stool", "Bar Pedestal")),
    ("desk", "Furniture", desk, ("Writing Desk", "Reception Desk", "Student Desk", "Drafting Workbench", "Archive Worktable")),
    ("pavilion", "Architecture", pavilion, ("Square Canopy", "Pentagon Shelter", "Hex Garden Gazebo", "Seven-post Pavilion", "Octagon Gazebo")),
    ("tower", "Architecture", tower, ("Keep Turret", "Watch Post", "Courtyard Tower", "Rampart Tower", "Citadel Lookout")),
    ("house", "Architecture", house, ("Fisher Cottage", "Garden Cottage", "Meadow Bungalow", "Merchant House", "Manor Annex")),
    ("bridge", "Architecture", bridge, ("Garden Footbridge", "Creek Crossing", "Canal Walkway", "Harbor Walkway", "Valley Trestle")),
    ("tree", "Nature", broadleaf, ("Apple Sapling", "Orchard Pear", "Round Maple", "Broad Oak", "Grove Crown")),
    ("rocks", "Nature", rocks, ("River Stone", "Boulder Pair", "Creek Stones", "Rock Outcrop", "Landslide Cluster")),
    ("succulent", "Nature", succulents, ("Jade Pot", "Aloe Pot", "Spiral Succulent", "Terrace Planter", "Desert Planter")),
    ("pot", "Containers", pot, ("Seedling Cup", "Herb Pot", "Studio Planter", "Patio Urn", "Courtyard Planter")),
    ("barrel", "Containers", barrel, ("Travel Keg", "Cider Cask", "Brewery Barrel", "Cellar Cask", "Cargo Barrel")),
    ("bin", "Containers", bins, ("Parcel Bin", "Tool Tote", "Recycling Bin", "Equipment Case", "Warehouse Hopper")),
    ("beacon", "Game props", beacon, ("Trail Beacon", "Signal Orb", "Marker Pylon", "Relay Tower", "Portal Beacon")),
    ("altar", "Game props", altar, ("Offering Plinth", "Shrine Steps", "Rune Dais", "Oracle Stand", "Temple Altar")),
    ("gate", "Game props", gate, ("Garden Gate Prop", "Cell Gate", "Dungeon Grate", "Fort Portcullis", "Vault Arch")),
]


def main():
    assets = [
        {"id": f"native-{family}-{index + 1}", "name": name, "category": category,
         "parts": recipe(index, COLORS[index])}
        for family, category, recipe, names in FAMILIES for index, name in enumerate(names)
    ]
    OUTPUT.write_text("[\n" + ",\n".join(json.dumps(asset, separators=(",", ":")) for asset in assets) + "\n]\n",
                      encoding="utf-8")


if __name__ == "__main__":
    main()
