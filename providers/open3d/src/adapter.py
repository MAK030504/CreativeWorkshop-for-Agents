"""Open3D provider: speaks provider-protocol@1 for 3D scans made of loose points."""
import json
import os
import sys

import numpy as np

PROVIDER = "open3d"
VERSION = "0.20.0"
NEIGHBOURS = 30


class Unusable(ValueError):
    """The input cannot be used, with advice on what to do about it."""

    def __init__(self, message, fix):
        super().__init__(message)
        self.fix = fix


def _open3d():
    """Load the library on first use, so that a missing system part becomes an error message and not a crash."""
    try:
        import open3d
    except ImportError as exc:
        if "libEGL" in str(exc):
            raise Unusable("this computer lacks the graphics library libEGL, which the 3D scan tool needs to start",
                           "install it once, on Debian or Ubuntu with: apt install libegl1") from exc
        raise
    open3d.utility.set_verbosity_level(open3d.utility.VerbosityLevel.Error)
    return open3d


def _ply_fields(path):
    fields = set()
    with open(path, "rb") as f:
        for line in f:
            words = line.split()
            if words[:1] == [b"end_header"]:
                break
            if words[:1] == [b"property"]:
                fields.add(words[-1])
    return fields


def _load(o3d, path):
    if path.lower().endswith(".ply") and {b"f_dc_0", b"rot_0"} <= _ply_fields(path):
        raise Unusable("this is a Gaussian splat, not a scan of points on a surface",
                       "export a point cloud from the program that made it")
    cloud = o3d.io.read_point_cloud(path)
    points = np.asarray(cloud.points)
    if len(points):
        cloud = cloud.select_by_index(np.flatnonzero(np.isfinite(points).all(axis=1)))
        cloud = cloud.remove_duplicated_points()
    if len(cloud.points) < 100:
        raise Unusable(f"the scan has {len(cloud.points)} usable points, too few to build a surface from",
                       "use a scan with at least 100 points")
    return cloud


def reconstruct_surface(o3d, path, s, out_dir):
    cloud = _load(o3d, path)
    if cloud.has_normals() and not np.asarray(cloud.normals).any():
        cloud.normals = o3d.utility.Vector3dVector()
    if not cloud.has_normals():
        cloud.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(NEIGHBOURS))
        cloud.orient_normals_consistent_tangent_plane(NEIGHBOURS)
    # One thread: with more, the corners move a little from run to run.
    mesh, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(cloud, depth=int(s["detail"]), n_threads=1)
    if not s["fill_gaps"]:
        spacing = float(np.median(np.asarray(cloud.compute_nearest_neighbor_distance())))
        cell = float(np.max(cloud.get_max_bound() - cloud.get_min_bound())) / 2 ** int(s["detail"])
        corners = o3d.geometry.PointCloud(mesh.vertices)
        away = np.asarray(corners.compute_point_cloud_distance(cloud))
        mesh.remove_vertices_by_mask(away > max(4 * spacing, 2 * cell))
    mesh.remove_degenerate_triangles()
    mesh.remove_unreferenced_vertices()
    if not len(mesh.triangles):
        raise Unusable("no surface could be built from these points", "use a denser scan")
    corners, faces = np.asarray(mesh.vertices), np.asarray(mesh.triangles)
    a, b, c = (corners[faces[:, i]] - corners.mean(axis=0) for i in range(3))
    if np.einsum("ij,ij->", a, np.cross(b, c)) < 0:         # built inside out
        mesh.triangles = o3d.utility.Vector3iVector(faces[:, ::-1].copy())
    mesh.compute_triangle_normals()         # STL cannot be written without them
    mesh.compute_vertex_normals()
    fmt = s["format"]
    out = os.path.join(out_dir, f"mesh.{fmt}")
    if not o3d.io.write_triangle_mesh(out, mesh):
        raise RuntimeError(f"the {fmt} file could not be written")
    return {"mesh": {"path": out, "format": fmt, "props": {
        "points": len(cloud.points), "vertices": len(mesh.vertices), "faces": len(mesh.triangles),
        "colors": mesh.has_vertex_colors() and fmt != "stl", "format": fmt, "bytes": os.path.getsize(out)}}}


HANDLERS = {"3d.pointcloud.reconstruct-surface": reconstruct_surface}


def invoke(params):
    cap = params["capability"].split("@")[0]
    if cap not in HANDLERS:
        raise LookupError(cap)
    return {"outputs": HANDLERS[cap](_open3d(), params["inputs"]["cloud"]["path"], params["settings"], params["output_dir"])}


def describe(_params):
    return {"provider": PROVIDER, "upstream_version": VERSION, "bindings": [f"{k}@1" for k in HANDLERS]}


METHODS = {"describe": describe, "invoke": invoke}


def _error(request_id, code, message, fix):
    return {"jsonrpc": "2.0", "id": request_id,
            "error": {"code": -32000, "message": message, "data": {"code": code, "message": message, "fix": fix}}}


def main():
    # The library prints from C++. Keep the protocol on a copy of stdout, and send everything else to stderr.
    replies = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)
    for line in sys.stdin:
        if not line.strip():
            continue
        req = json.loads(line)
        rid = req.get("id")
        method = METHODS.get(req.get("method"))
        try:
            if method is None:
                resp = _error(rid, "protocol.unknown-method", f"unknown method {req.get('method')!r}", "use describe or invoke")
            else:
                resp = {"jsonrpc": "2.0", "id": rid, "result": method(req.get("params") or {})}
        except Unusable as exc:
            resp = _error(rid, "provider.failed", str(exc), exc.fix)
        except LookupError as exc:
            resp = _error(rid, "provider.unsupported", f"open3d does not implement {exc}", "check machine.yaml bindings")
        except Exception as exc:
            resp = _error(rid, "provider.failed", f"{type(exc).__name__}: {exc}", "check that the input is a valid 3D scan")
        replies.write(json.dumps(resp) + "\n")
        replies.flush()


if __name__ == "__main__":
    main()
