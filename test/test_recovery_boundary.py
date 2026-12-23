"""Unit tests for Hessian recovery on domain boundaries."""

import firedrake as fd
import pytest
import ufl

from adapt_common.math import construct_basis
from adapt_common.recovery import recover_boundary_hessian


def uniform_mesh(n):
    r"""Create a uniform 2D mesh of :math:`[-1, 1]^2`."""
    length = 2.0
    base = fd.SquareMesh(n, n, length)
    coords = fd.Function(base.coordinates)
    coords.interpolate(2 * (coords - fd.as_vector([0.5 * length] * 2)))
    return fd.Mesh(coords)


def bowl(mesh):
    """Return the quadratic bowl sensor function."""
    return 0.5 * sum([xi**2 for xi in mesh.coordinates])


def test_unrecognised_boundary_method_error():
    """Check that an unsupported recovery method raises a ValueError."""
    mesh = uniform_mesh(4)
    f = bowl(mesh)
    with pytest.raises(ValueError) as excinfo:
        recover_boundary_hessian(f, method="some_method")
    msg = "Recovery method 'some_method' not supported for Hessians on the boundary."
    assert str(excinfo.value) == msg


def test_boundary_mixed_l2():
    """Test boundary Hessian recovery using mixed L2 projection."""
    # FIXME: 3D case for boundary recovery using mixed L2 projection
    mesh = uniform_mesh(4)
    f = bowl(mesh)
    H = recover_boundary_hessian(f, method="mixed_L2")

    # Check that directional derivatives on the boundary are zero
    for s in construct_basis(ufl.FacetNormal(mesh))[1:]:
        dHds = abs(fd.assemble(ufl.dot(ufl.div(H), s) * ufl.ds))
        assert dHds < 5.0e-08


def test_boundary_clement():
    """Test boundary Hessian recovery using Clement interpolation."""
    mesh = uniform_mesh(20)
    f = bowl(mesh)
    H = recover_boundary_hessian(f, method="Clement")

    # Check that directional derivatives on the boundary are zero
    for s in construct_basis(ufl.FacetNormal(mesh))[1:]:
        dHds = abs(fd.assemble(ufl.dot(ufl.div(H), s) * ufl.ds))
        assert dHds < 2.0e-08
