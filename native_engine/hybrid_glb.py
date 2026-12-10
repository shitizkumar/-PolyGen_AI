"""Read and rewrite a restricted, self-contained GLB without image dependencies."""

import json
import struct

import numpy as np
import trimesh

from native_engine.hybrid_image import decode
from texture_engine.validation import validate_png

MAX_GLB = 6 * 1024 * 1024
MAX_FACES = 3000
MAX_VERTICES = 9000


class SourceGlb:
    def __init__(self, data, checkpoint):
        if not 28 <= len(data) <= MAX_GLB or struct.unpack_from("<4sII", data) != (b"glTF",2,len(data)):
            raise ValueError("Use a self-contained GLB at most 6 MiB.")
        size, kind = struct.unpack_from("<I4s", data, 12)
        start = 20+size
        if kind != b"JSON" or size > 256*1024 or start+8 > len(data):
            raise ValueError("Invalid GLB JSON chunk.")
        binary_size, kind = struct.unpack_from("<I4s",data,start)
        if kind != b"BIN\0" or start+8+binary_size != len(data):
            raise ValueError("GLB must contain one embedded binary buffer.")
        self.tree = json.loads(data[20:start])
        self.binary = data[start+8:]
        tree = self.tree
        pending = [tree]
        while pending:
            item = pending.pop()
            if isinstance(item, dict):
                if "uri" in item or item.get("extensions"):
                    raise ValueError("External resources and GLB extensions are unsupported.")
                pending.extend(item.values())
            elif isinstance(item, list):
                pending.extend(item)
        if tree.get("extensionsUsed") or tree.get("extensionsRequired") or tree.get("animations") or tree.get("skins"):
            raise ValueError("Refinement supports plain static GLB geometry.")
        [buffer] = tree["buffers"]
        if "uri" in buffer or not 0 <= len(self.binary)-buffer["byteLength"] <= 3:
            raise ValueError("External buffers are unsupported.")
        if len(tree["nodes"]) != 1 or len(tree["meshes"]) != 1 or len(tree["scenes"]) != 1:
            raise ValueError("Use a GLB with one identity mesh node and one scene.")
        node = tree["nodes"][0]
        if node.get("mesh") != 0 or set(node) & {"translation","scale","rotation","matrix","children","extensions","weights"} or tree["scenes"][0].get("nodes") != [0] or tree.get("scene",0) != 0:
            raise ValueError("Apply node transforms before refining the GLB.")
        [primitive] = tree["meshes"][0]["primitives"]
        if primitive.get("mode",4) != 4 or primitive.get("targets") or primitive.get("extensions"):
            raise ValueError("Use a single indexed triangle primitive.")
        attributes = primitive["attributes"]
        if set(attributes) & {"COLOR_0","JOINTS_0","WEIGHTS_0"}:
            raise ValueError("Remove vertex colors and rigging before refining the GLB.")
        for image in tree.get("images",[]):
            checkpoint()
            if "uri" in image or "bufferView" not in image or image.get("mimeType") != "image/png":
                raise ValueError("Only embedded PNG textures are supported during GLB refinement.")
            validate_png(self._view(image["bufferView"]))
        vertices = self._accessor(attributes["POSITION"], "VEC3", {5126:"<f4"}, MAX_VERTICES)
        uv = self._accessor(attributes["TEXCOORD_0"], "VEC2", {5126:"<f4"}, MAX_VERTICES)
        indices = self._accessor(primitive["indices"], "SCALAR", {5121:"u1",5123:"<u2",5125:"<u4"}, MAX_FACES*3)
        if len(uv) != len(vertices) or len(indices)%3 or np.max(indices) >= len(vertices):
            raise ValueError("Invalid GLB topology or texture coordinates.")
        if not np.isfinite(vertices).all() or np.max(np.abs(vertices)) > 1e6 or not ((uv >= 0) & (uv <= 1)).all():
            raise ValueError("Expected finite positions and UV coordinates in [0, 1].")
        uv[:,1] = 1-uv[:,1]
        self.mesh = trimesh.Trimesh(vertices=vertices,faces=indices.reshape(-1,3),process=False,
                                    visual=trimesh.visual.TextureVisuals(uv=uv))
        if (self.mesh.area_faces <= 1e-12).any() or np.count_nonzero(self.mesh.extents > 1e-6) != 3:
            raise ValueError("Refinement needs nondegenerate 3D geometry.")
        surface = tree["materials"][primitive["material"]]
        self.pbr = surface["pbrMetallicRoughness"]
        if self.pbr.get("baseColorFactor",[1,1,1,1]) != [1,1,1,1]:
            raise ValueError("Bake the material's base-color factor into its atlas before refining.")
        self.binding = self.pbr["baseColorTexture"]
        if self.binding.get("texCoord",0) != 0 or self.binding.get("extensions"):
            raise ValueError("Refinement requires base color on the primary UV set.")
        self.texture = tree["textures"][self.binding["index"]]
        if self.texture.get("extensions"):
            raise ValueError("Compressed or transformed base textures are unsupported.")
        image = tree["images"][self.texture["source"]]
        self.original = decode(self._view(image["bufferView"]), checkpoint)

    def _view(self,index):
        if type(index) is not int or index < 0:
            raise ValueError("Invalid GLB buffer view.")
        view = self.tree["bufferViews"][index]
        start,length = view.get("byteOffset",0),view["byteLength"]
        if view.get("buffer") != 0 or not 0 <= start < start+length <= len(self.binary):
            raise ValueError("Invalid embedded range.")
        return self.binary[start:start+length]

    def _accessor(self,index,kind,types,limit):
        if type(index) is not int or index < 0:
            raise ValueError("Invalid GLB accessor.")
        descriptor = self.tree["accessors"][index]
        count, offset = descriptor["count"], descriptor.get("byteOffset",0)
        size = {"VEC3":3,"VEC2":2,"SCALAR":1}[kind]
        if (descriptor["type"] != kind or descriptor["componentType"] not in types
                or "sparse" in descriptor or descriptor.get("normalized") or not 1 <= count <= limit):
            raise ValueError("Unsupported GLB accessor.")
        view_id = descriptor["bufferView"]
        data = self._view(view_id)
        dtype = np.dtype(types[descriptor["componentType"]])
        stride = size*dtype.itemsize
        if self.tree["bufferViews"][view_id].get("byteStride",stride) != stride:
            raise ValueError("Interleaved GLB accessors are unsupported.")
        if not 0 <= offset <= len(data)-count*stride:
            raise ValueError("GLB accessor exceeds the buffer.")
        return np.frombuffer(data,dtype=dtype,count=count*size,offset=offset).reshape(count,size).copy()

    def refined(self,png):
        validate_png(png)
        tree = self.tree
        binary = self.binary + b"\0"*(-len(self.binary)%4)
        tree["bufferViews"].append({"buffer":0,"byteOffset":len(binary),"byteLength":len(png)})
        tree["images"].append({"bufferView":len(tree["bufferViews"])-1,"mimeType":"image/png"})
        tree["textures"].append({**self.texture,"source":len(tree["images"])-1})
        self.binding["index"] = len(tree["textures"])-1
        binary += png
        tree["buffers"][0]["byteLength"] = len(binary)
        binary += b"\0"*(-len(binary)%4)
        encoded = json.dumps(tree,separators=(",",":"),allow_nan=False).encode()
        encoded += b" "*(-len(encoded)%4)
        return (struct.pack("<4sII",b"glTF",2,28+len(encoded)+len(binary)) +
                struct.pack("<I4s",len(encoded),b"JSON")+encoded +
                struct.pack("<I4s",len(binary),b"BIN\0")+binary)
