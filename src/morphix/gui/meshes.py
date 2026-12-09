import jax
import jax.numpy as jnp
import numpy as np
import pygfx as gfx

from .. import harmonics


class MorphologyMesher:
    """Create meshes that approximate cell morphologies.

    Samples the radial function given by the spherical harmonics coefficients
    of a cell on the vertices of a subdivided icosahedron.

    Args:
        subdivisions:

            How often to subdivide the icosahedron, i.e., the resolution of
            the meshes. The number of triangles is `20 * 4**subdivisions`.
    """

    def __init__(self, subdivisions: int = 3):
        template = gfx.icosahedron_geometry(radius=1.0, subdivisions=subdivisions)
        directions = np.array(template.positions.data, dtype=np.float64)
        directions /= np.linalg.norm(directions, axis=-1, keepdims=True)
        self.directions = directions.astype(np.float32)
        self.indices = np.array(template.indices.data)
        self._tables = {}

    def _get_tables(self, degree: int):
        """Harmonics and their (tangential) gradients at each vertex."""
        if degree not in self._tables:

            def basis(p):
                return harmonics.real_sph_harm(p / jnp.linalg.norm(p), degree)

            directions = jnp.array(self.directions)
            values = jax.vmap(basis)(directions)
            gradients = jax.vmap(jax.jacfwd(basis))(directions)
            self._tables[degree] = (np.array(values), np.array(gradients))

        return self._tables[degree]

    def radii(self, morphology) -> np.ndarray:
        """Radial extent at each vertex.

        Args:
            morphology:

                Spherical harmonics coefficients of shape `(..., n)`.

        Returns:
            Array of shape `(..., num_vertices)`.
        """
        morphology = np.asarray(morphology, dtype=np.float32)
        values, _ = self._get_tables(harmonics.degree_of(morphology))
        return morphology @ values.T

    def geometry(self, morphology) -> gfx.Geometry:
        """Create a mesh geometry (centered at the origin) for a single cell."""
        morphology = np.asarray(morphology, dtype=np.float32)
        values, gradients = self._get_tables(harmonics.degree_of(morphology))

        radii = values @ morphology
        positions = self.directions * radii[:, None]

        # the surface is the zero level set of |p| - r(p/|p|), its gradient
        # (the surface normal) is proportional to r*u - grad r(u)
        normals = positions - np.einsum("vnd,n->vd", gradients, morphology)
        normals /= np.clip(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-8, None)

        return gfx.Geometry(
            positions=positions.astype(np.float32),
            normals=normals.astype(np.float32),
            indices=self.indices,
        )
