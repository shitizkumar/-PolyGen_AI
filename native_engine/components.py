"""Reusable solid components and their intended default appearances."""

from math import pi

from native_engine.catalog_source import ball, box, cylinder, cone


def component(name, material, parts):
    return {"id": name, "name": name, "parts": parts, "material": material}


COMPONENTS = {
    "beam": component("beam", "wood", [box(0, .12, 0, 1.6, .24, .24, "#9f7653")]),
    "panel": component("panel", "wood", [box(0, .55, 0, .95, 1.1, .09, "#c39869")]),
    "platform": component("platform", "wood", [box(0, .09, 0, 1.2, .18, 1.2, "#a16e48")]),
    "post": component("post", "metal", [cylinder(0, .52, 0, .09, .12, 1.04, "#9ba9b8")]),
    "sphere": component("sphere", "plastic", [ball(0, .19, 0, .19, "#728cc4")]),
    "wheel": component("wheel", "metal", [
        ("torus", (.29, .045, 8, 20), (0, .34, 0), "#343740"),
        ("cylinder", (.17, .17, .09, 12), (0, .34, 0), "#8293a4", (pi / 2, 0, 0)),
    ]),
    "lamp": component("lamp", "metal", [
        cylinder(0, .035, 0, .145, .16, .07, "#67778c"),
        cylinder(0, .245, 0, .022, .027, .41, "#67778c"),
        cylinder(0, .475, 0, .085, .16, .17, "#f0cb7e"),
    ]),
    "box": component("box", "wood", [box(0, .21, 0, .54, .42, .46, "#a66b45")]),
    "cone": component("cone", "plastic", [cone(0, .29, 0, .22, .58, "#d77249")]),
    "cylinder": component("cylinder", "metal", [cylinder(0, .24, 0, .20, .20, .48, "#8091a1")]),
    "shelf": component("shelf", "wood", [box(0, .055, 0, .86, .11, .30, "#b58a63")]),
}
