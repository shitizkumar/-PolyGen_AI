"""Orthographic alignment, bounded triangle rasterization and UV projection."""

import numpy as np

from native_engine.hybrid_image import VIEW_SIZE
from scripts.evaluate_reconstruction import score

FRAMES = {
    "front": np.array([[1,0,0], [0,1,0], [0,0,1]]),
    "back": np.array([[-1,0,0], [0,1,0], [0,0,-1]]),
    "side": np.array([[0,0,-1], [0,1,0], [1,0,0]]),
}


def samples(triangle, width, height):
    x0, y0 = np.maximum(0, np.ceil(triangle.min(axis=0)).astype(int))
    x1, y1 = np.minimum([width-1,height-1], np.floor(triangle.max(axis=0)).astype(int))
    a, b, c = triangle
    ab, ac = b-a, c-a
    det = ab[0]*ac[1]-ab[1]*ac[0]
    if x0 > x1 or y0 > y1 or abs(det) < 1e-9:
        return np.empty(0, int), np.empty(0, int), np.empty((0,3))
    yy, xx = np.mgrid[y0:y1+1,x0:x1+1]
    tx, ty = xx-a[0], yy-a[1]
    wb = (tx*ac[1]-ty*ac[0])/det
    wc = (ab[0]*ty-ab[1]*tx)/det
    wa = 1-wb-wc
    valid = (wa >= -1e-8) & (wb >= -1e-8) & (wc >= -1e-8)
    return yy[valid], xx[valid], np.column_stack((wa[valid],wb[valid],wc[valid]))


class Camera:
    def __init__(self, mesh, orientation, reference, checkpoint):
        self.frame = FRAMES[orientation]
        self.world = mesh.vertices @ self.frame.T
        mid = (self.world.max(axis=0)+self.world.min(axis=0))/2
        extents = np.ptp(self.world, axis=0)
        # Fit one view scale. Aspect mismatches are checked independently.
        self.scale = (VIEW_SIZE-12) / max(extents[:2])
        self.center = mid[:2]
        self.points = self.project(self.world)
        self.depth = np.full((VIEW_SIZE,VIEW_SIZE), -np.inf)
        self.faces = np.full((VIEW_SIZE,VIEW_SIZE), -1, dtype=np.int32)
        self.bary = np.zeros((VIEW_SIZE,VIEW_SIZE,3), dtype=np.float32)
        for index, face in enumerate(mesh.faces):
            if index % 32 == 0:
                checkpoint()
            y,x,weights = samples(self.points[face], VIEW_SIZE, VIEW_SIZE)
            depth = weights @ self.world[face,2]
            visible = depth > self.depth[y,x]
            y,x = y[visible],x[visible]
            self.depth[y,x] = depth[visible]
            self.faces[y,x] = index
            self.bary[y,x] = weights[visible]
        self.mask = self.faces >= 0
        union = np.count_nonzero(self.mask | reference.mask)
        self.iou = np.count_nonzero(self.mask & reference.mask) / max(1, union)
        self.aspect_agreement = min(extents[0]/extents[1]/reference.aspect, reference.aspect/(extents[0]/extents[1]))

    def project(self, camera_points):
        return (camera_points[..., :2]-self.center) * [self.scale,-self.scale] + (VIEW_SIZE-1)/2


def atlas_points(uv, width, height):
    return uv * [width,-height] + [-.5,height-.5]


def _edge_weight(mask):
    # Fade the reference's outer two pixels to reduce background bleeding.
    inner = mask.copy()
    weights = mask.astype(np.float32) * .2
    for _ in range(2):
        inner &= (np.roll(inner,1,0) & np.roll(inner,-1,0) &
                  np.roll(inner,1,1) & np.roll(inner,-1,1))
        weights += .4 * inner
    return weights


def bake(mesh, cameras, references, original, checkpoint):
    height,width = original.shape[:2]
    atlas = atlas_points(mesh.visual.uv, width, height)
    output = original.copy()
    touched = np.zeros((height,width), np.int32)
    confidence = np.zeros((height,width), np.float32)
    atlas_color = np.zeros((height,width,3), np.float32)
    positions = np.zeros_like(atlas_color)
    conflicted = np.zeros((height,width),bool)
    tolerance = max(mesh.extents) * 1e-5
    edges = {key: _edge_weight(value.mask) for key,value in references.items()}
    for index, face in enumerate(mesh.faces):
        if index % 16 == 0:
            checkpoint()
        y,x,bary = samples(atlas[face], width, height)
        if not len(y):
            continue
        world = bary @ mesh.vertices[face]
        occupied = touched[y,x] > 0
        conflicted[y,x] |= occupied & (np.linalg.norm(positions[y,x]-world,axis=1) > tolerance)
        positions[y[~occupied],x[~occupied]] = world[~occupied]
        touched[y,x] += 1
        colors = np.zeros((len(y),3), np.float32)
        moments = np.zeros_like(colors)
        weights = np.zeros(len(y), np.float32)
        for key, camera in cameras.items():
            facing = float(mesh.face_normals[index] @ camera.frame[2])
            if facing <= .10:
                continue
            xyz = world @ camera.frame.T
            u,v = np.clip(np.round(camera.project(xyz)).astype(int), 0, VIEW_SIZE-1).T
            margin = 1.25 / camera.scale * max(1, 1/facing)
            visible = references[key].mask[v,u] & (np.abs(camera.depth[v,u]-xyz[:,2]) <= margin)
            weight = visible * edges[key][v,u] * facing**2 * camera.iou
            observed = references[key].rgb[v,u].astype(np.float32)
            colors += weight[:,None] * observed
            moments += weight[:,None] * observed**2
            weights += weight
        valid = weights > 0
        mean = colors[valid] / weights[valid,None]
        variance = np.maximum(moments[valid]/weights[valid,None]-mean**2,0).mean(axis=1)
        strength = np.minimum(1,weights[valid]*1.25) / (1+variance/900)
        row,col = y[valid],x[valid]
        replace = strength > confidence[row,col]
        confidence[row[replace],col[replace]] = strength[replace]
        atlas_color[row[replace],col[replace]] = mean[replace]
    # UVs shared by several triangles may represent unrelated surfaces.
    valid = ~conflicted & (confidence > 0)
    alpha = confidence[valid,None]
    output[valid,:3] = np.rint((1-alpha)*original[valid,:3]+alpha*atlas_color[valid]).astype(np.uint8)
    return output, valid, touched


def evaluate(mesh, cameras, references, texture):
    reports = {}
    height,width = texture.shape[:2]
    for key,camera in cameras.items():
        mask = camera.mask
        face = mesh.faces[camera.faces[mask]]
        uv = np.einsum("ij,ijk->ik", camera.bary[mask], mesh.visual.uv[face])
        xy = np.clip(np.round(atlas_points(uv,width,height)).astype(int), [0,0], [width-1,height-1])
        rendered = np.full_like(references[key].rgb, 128)
        rendered[mask] = texture[xy[:,1],xy[:,0],:3]
        metrics = score(references[key].rgb/255, rendered/255, references[key].mask, mask)
        common = references[key].mask & mask
        error = np.abs(rendered[common].astype(float)-references[key].rgb[common]).mean()/255
        reports[key] = {"ssim": metrics["ssim"], "silhouette_iou": camera.iou,
                        "colour_similarity": float(1-error)}
    return reports
