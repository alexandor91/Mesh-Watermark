import pymeshlab as ml
import os

def ensure_min_vertices(
    input_mesh_path,
    output_mesh_path,
    min_vertices=8096,
    max_iters=10,
    initial_targetlen_percent=1.0,
    targetlen_decay=0.7
):
    """
    Ensure the mesh has at least `min_vertices` vertices by
    subdividing large triangles via isotropic remeshing.

    Parameters
    ----------
    input_mesh_path : str
        Path to input mesh (.obj / .ply / .stl)
    output_mesh_path : str
        Path to save processed mesh
    min_vertices : int
        Minimum required number of vertices
    max_iters : int
        Maximum remeshing iterations (safety)
    initial_targetlen_percent : float
        Initial edge length as % of bbox diagonal
    targetlen_decay : float
        Multiplier to reduce edge length each iteration
    """

    ms = ml.MeshSet()
    ms.load_new_mesh(input_mesh_path)

    cur_v = ms.current_mesh().vertex_number()
    print(f"[INFO] Initial vertices: {cur_v}")

    if cur_v >= min_vertices:
        print("[INFO] Vertex count already sufficient. Saving mesh.")
        ms.save_current_mesh(output_mesh_path)
        return

    targetlen = initial_targetlen_percent

    for it in range(max_iters):
        print(f"[INFO] Remeshing iteration {it+1}")
        print(f"       targetlen = {targetlen:.4f} % of bbox diagonal")

        ms.apply_filter(
            "isotropic_explicit_remeshing",
            targetlen=ml.Percentage(targetlen),
            iterations=3,
            adaptive=True,
            featuredeg=30.0,
            checksurfdist=True
        )

        cur_v = ms.current_mesh().vertex_number()
        cur_f = ms.current_mesh().face_number()
        print(f"       vertices = {cur_v}, faces = {cur_f}")

        if cur_v >= min_vertices:
            print("[INFO] Target vertex count reached.")
            break

        targetlen *= targetlen_decay  # force more subdivision

    if cur_v < min_vertices:
        print(
            f"[WARNING] Max iterations reached. "
            f"Vertices = {cur_v} < {min_vertices}"
        )

    ms.save_current_mesh(output_mesh_path)
    print(f"[INFO] Saved remeshed mesh to {output_mesh_path}")


# ------------------ Example usage ------------------

if __name__ == "__main__":
    input_mesh = "input.obj"
    output_mesh = "output_remeshed.ply"

    ensure_min_vertices(
        input_mesh_path=input_mesh,
        output_mesh_path=output_mesh,
        min_vertices=8096
    )
