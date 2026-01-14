"""
Mesh conversion service for 3D printing formats.
Extracted from app.py lines 334-793.
"""

import os
from typing import Optional

import numpy as np
import trimesh


def convert_to_stl(input_path: str, output_path: Optional[str] = None) -> str:
    """
    Convert a 3D model (GLB, OBJ) to STL format for 3D printing.
    Returns path to the STL file.
    """
    if output_path is None:
        output_dir = os.path.dirname(input_path)
        output_path = os.path.join(output_dir, "model.stl")

    print(f"Converting {input_path} to STL...")

    mesh = trimesh.load(input_path)

    if isinstance(mesh, trimesh.Scene):
        meshes = [g for g in mesh.geometry.values() if isinstance(g, trimesh.Trimesh)]
        if meshes:
            mesh = trimesh.util.concatenate(meshes)
        else:
            raise ValueError("No valid meshes found in the file")

    if hasattr(mesh, 'fill_holes'):
        mesh.fill_holes()
    if hasattr(mesh, 'fix_normals'):
        mesh.fix_normals()

    mesh.export(output_path, file_type="stl")
    print(f"  Saved STL: {output_path}")

    return output_path


def convert_to_3mf(input_path: str, output_path: Optional[str] = None) -> str:
    """
    Convert a GLB model to 3MF format with full vertex colors using lib3mf.

    lib3mf is the official 3MF Consortium library and properly supports
    vertex colors via ColorGroups, which PyMeshLab does not.

    Returns path to the 3MF file.
    Raises an exception if conversion fails or color data is lost.
    """
    if output_path is None:
        output_dir = os.path.dirname(input_path)
        output_path = os.path.join(output_dir, "model.3mf")

    print(f"Converting {input_path} to 3MF with lib3mf...")

    import lib3mf
    from lib3mf import get_wrapper

    # Load the GLB with trimesh to get vertices, faces, and colors
    mesh = trimesh.load(input_path, force='mesh')

    print(f"  Loaded mesh: {len(mesh.vertices)} vertices, {len(mesh.faces)} faces")

    # Get vertex colors
    vertex_colors = None

    if hasattr(mesh.visual, 'vertex_colors') and mesh.visual.vertex_colors is not None:
        vc = mesh.visual.vertex_colors
        if len(vc) == len(mesh.vertices) and not np.all(vc == vc[0]):
            vertex_colors = vc
            print(f"  Has vertex colors: True ({len(vertex_colors)} colors)")

    if vertex_colors is None and hasattr(mesh.visual, 'to_color'):
        print("  Converting texture to vertex colors...")
        try:
            color_visual = mesh.visual.to_color()
            if hasattr(color_visual, 'vertex_colors') and color_visual.vertex_colors is not None:
                vertex_colors = color_visual.vertex_colors
                print(f"  Converted to vertex colors: {len(vertex_colors)} colors")
        except Exception as e:
            print(f"  Warning: Could not convert texture to vertex colors: {e}")

    if vertex_colors is None:
        raise RuntimeError(
            "GLB file has no vertex colors and texture conversion failed. "
            "Check that O-Voxel exported colors correctly."
        )

    # Create lib3mf model
    wrapper = get_wrapper()
    model = wrapper.CreateModel()

    mesh_object = model.AddMeshObject()
    mesh_object.SetName("ColoredMesh")

    # Add vertices
    vertices = mesh.vertices.astype(np.float64)
    for v in vertices:
        pos = lib3mf.Position()
        pos.Coordinates[0] = float(v[0])
        pos.Coordinates[1] = float(v[1])
        pos.Coordinates[2] = float(v[2])
        mesh_object.AddVertex(pos)

    # Add triangles
    faces = mesh.faces.astype(np.uint32)
    for f in faces:
        tri = lib3mf.Triangle()
        tri.Indices[0] = int(f[0])
        tri.Indices[1] = int(f[1])
        tri.Indices[2] = int(f[2])
        mesh_object.AddTriangle(tri)

    # Create color group for vertex colors
    color_group = model.AddColorGroup()

    color_to_id = {}

    def get_color_id(rgba):
        key = tuple(rgba[:3])
        if key not in color_to_id:
            color = lib3mf.Color()
            color.Red = int(rgba[0])
            color.Green = int(rgba[1])
            color.Blue = int(rgba[2])
            color.Alpha = int(rgba[3]) if len(rgba) > 3 else 255
            color_id = color_group.AddColor(color)
            color_to_id[key] = color_id
        return color_to_id[key]

    # Set triangle properties with per-vertex colors
    print("  Assigning vertex colors to triangles...")
    resource_id = color_group.GetResourceID()

    for i, face in enumerate(faces):
        c0 = vertex_colors[face[0]]
        c1 = vertex_colors[face[1]]
        c2 = vertex_colors[face[2]]

        id0 = get_color_id(c0)
        id1 = get_color_id(c1)
        id2 = get_color_id(c2)

        props = lib3mf.TriangleProperties()
        props.ResourceID = resource_id
        props.PropertyIDs[0] = id0
        props.PropertyIDs[1] = id1
        props.PropertyIDs[2] = id2
        mesh_object.SetTriangleProperties(i, props)

    print(f"  Created {len(color_to_id)} unique colors")

    mesh_object.SetObjectLevelProperty(resource_id, 1)

    model.AddBuildItem(mesh_object, wrapper.GetIdentityTransform())

    writer = model.QueryWriter("3mf")
    writer.WriteToFile(output_path)

    print(f"  Saved 3MF with vertex colors: {output_path}")

    return output_path


def convert_to_3mf_printable(input_path: str, output_path: Optional[str] = None) -> str:
    """
    Convert a GLB model to a print-ready 3MF format using PyMeshLab.

    This version applies mesh repair operations to fix common issues that
    cause problems with 3D printing.

    Returns path to the 3MF file.
    Raises an exception if conversion fails or color data is lost.
    """
    if output_path is None:
        output_dir = os.path.dirname(input_path)
        output_path = os.path.join(output_dir, "model_printable.3mf")

    print(f"Converting {input_path} to print-ready 3MF...")

    # Step 1: Use trimesh to convert texture to vertex colors
    print("  Loading GLB with trimesh for color extraction...")
    tm_mesh = trimesh.load(input_path, force='mesh')
    print(f"  Loaded mesh: {len(tm_mesh.vertices)} vertices, {len(tm_mesh.faces)} faces")

    vertex_colors = None
    if hasattr(tm_mesh.visual, 'vertex_colors') and tm_mesh.visual.vertex_colors is not None:
        vc = tm_mesh.visual.vertex_colors
        if len(vc) == len(tm_mesh.vertices) and not np.all(vc == vc[0]):
            vertex_colors = vc
            print(f"  Found existing vertex colors: {len(vertex_colors)} colors")

    if vertex_colors is None and hasattr(tm_mesh.visual, 'to_color'):
        print("  Converting texture to vertex colors...")
        try:
            color_visual = tm_mesh.visual.to_color()
            if hasattr(color_visual, 'vertex_colors') and color_visual.vertex_colors is not None:
                vertex_colors = color_visual.vertex_colors
                tm_mesh.visual = color_visual
                print(f"  Converted to vertex colors: {len(vertex_colors)} colors")
        except Exception as e:
            print(f"  Warning: Could not convert texture to vertex colors: {e}")

    if vertex_colors is None:
        raise RuntimeError(
            "GLB file has no vertex colors and texture conversion failed."
        )

    # Save as PLY with vertex colors for PyMeshLab
    temp_ply = os.path.join(os.path.dirname(input_path), "temp_colored.ply")
    tm_mesh.export(temp_ply, file_type='ply')
    print(f"  Saved temporary PLY with vertex colors")

    # Step 2: Load into PyMeshLab for mesh repairs
    import pymeshlab

    ms = pymeshlab.MeshSet()
    ms.load_new_mesh(temp_ply)

    mesh = ms.current_mesh()
    print(f"  PyMeshLab loaded: {mesh.vertex_number()} vertices, {mesh.face_number()} faces")
    print(f"  Has vertex colors: {mesh.has_vertex_color()}")

    if not mesh.has_vertex_color():
        raise RuntimeError("Vertex colors were not preserved in PLY transfer.")

    # Mesh repair operations
    print("  Applying mesh repairs for 3D printing...")

    initial_vertices = ms.current_mesh().vertex_number()
    initial_faces = ms.current_mesh().face_number()

    print("    - Removing duplicate vertices...")
    ms.meshing_remove_duplicate_vertices()

    print("    - Removing duplicate faces...")
    ms.meshing_remove_duplicate_faces()

    print("    - Removing zero-area faces...")
    ms.meshing_remove_null_faces()

    print("    - Removing unreferenced vertices...")
    ms.meshing_remove_unreferenced_vertices()

    print("    - Removing small disconnected components (<5% diameter)...")
    try:
        ms.meshing_remove_connected_component_by_diameter(
            mincomponentdiag=pymeshlab.PercentageValue(5.0)
        )
    except Exception as e:
        print(f"      Warning: Could not remove small components: {e}")

    print("    - Repairing non-manifold edges...")
    try:
        ms.meshing_repair_non_manifold_edges()
    except Exception as e:
        print(f"      Warning: Could not repair non-manifold edges: {e}")

    print("    - Repairing non-manifold vertices...")
    try:
        ms.meshing_repair_non_manifold_vertices()
    except Exception as e:
        print(f"      Warning: Could not repair non-manifold vertices: {e}")

    print("    - Closing small holes (up to 100 edges)...")
    try:
        ms.meshing_close_holes(maxholesize=100)
    except Exception as e:
        print(f"      Warning: Could not close holes: {e}")

    final_vertices = ms.current_mesh().vertex_number()
    final_faces = ms.current_mesh().face_number()
    print(f"  Mesh repair complete:")
    print(f"    Vertices: {initial_vertices} -> {final_vertices} ({final_vertices - initial_vertices:+d})")
    print(f"    Faces: {initial_faces} -> {final_faces} ({final_faces - initial_faces:+d})")

    mesh = ms.current_mesh()
    if not mesh.has_vertex_color():
        raise RuntimeError("Vertex colors were lost during mesh repair operations.")

    # Extract data directly from PyMeshLab
    import lib3mf
    from lib3mf import get_wrapper

    mesh.compact()

    vertices = mesh.vertex_matrix()
    faces = mesh.face_matrix()
    vertex_colors_float = mesh.vertex_color_matrix()
    vertex_colors = (vertex_colors_float * 255).astype(np.uint8)

    print(f"  Extracted from PyMeshLab: {len(vertices)} vertices, {len(faces)} faces, {len(vertex_colors)} colors")

    # Create lib3mf model
    wrapper = get_wrapper()
    model = wrapper.CreateModel()

    mesh_object = model.AddMeshObject()
    mesh_object.SetName("PrintReadyMesh")

    for v in vertices:
        pos = lib3mf.Position()
        pos.Coordinates[0] = float(v[0])
        pos.Coordinates[1] = float(v[1])
        pos.Coordinates[2] = float(v[2])
        mesh_object.AddVertex(pos)

    for f in faces:
        tri = lib3mf.Triangle()
        tri.Indices[0] = int(f[0])
        tri.Indices[1] = int(f[1])
        tri.Indices[2] = int(f[2])
        mesh_object.AddTriangle(tri)

    color_group = model.AddColorGroup()

    color_to_id = {}

    def get_color_id(rgba):
        key = (int(rgba[0]), int(rgba[1]), int(rgba[2]))
        if key not in color_to_id:
            color = lib3mf.Color()
            color.Red = int(rgba[0])
            color.Green = int(rgba[1])
            color.Blue = int(rgba[2])
            color.Alpha = int(rgba[3]) if len(rgba) > 3 else 255
            color_id = color_group.AddColor(color)
            color_to_id[key] = color_id
        return color_to_id[key]

    print("  Assigning vertex colors to triangles...")
    resource_id = color_group.GetResourceID()

    for i, face in enumerate(faces):
        c0 = vertex_colors[face[0]]
        c1 = vertex_colors[face[1]]
        c2 = vertex_colors[face[2]]

        id0 = get_color_id(c0)
        id1 = get_color_id(c1)
        id2 = get_color_id(c2)

        props = lib3mf.TriangleProperties()
        props.ResourceID = resource_id
        props.PropertyIDs[0] = id0
        props.PropertyIDs[1] = id1
        props.PropertyIDs[2] = id2
        mesh_object.SetTriangleProperties(i, props)

    print(f"  Created {len(color_to_id)} unique colors")

    mesh_object.SetObjectLevelProperty(resource_id, 1)

    model.AddBuildItem(mesh_object, wrapper.GetIdentityTransform())

    writer = model.QueryWriter("3mf")
    writer.WriteToFile(output_path)

    # Clean up temporary PLY file
    try:
        os.remove(temp_ply)
    except Exception:
        pass

    print(f"  Saved print-ready 3MF with vertex colors: {output_path}")

    return output_path
