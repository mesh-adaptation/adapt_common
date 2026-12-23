"""Unit tests for orthogonalisation."""

import firedrake as fd
import numpy as np
import pytest
import ufl

from adapt_common.math import construct_basis, gram_schmidt


@pytest.fixture(autouse=True)
def seed_random():
    """Set a reproducible random seed for each test."""
    np.random.seed(0)


@pytest.fixture(params=[2, 3])
def dim(request):
    """Fixture for the vector dimension."""
    return request.param


def test_gram_schmidt_type_error_numpy():
    """Check that mixing NumPy arrays with other types raises a TypeError."""
    with pytest.raises(TypeError) as excinfo:
        gram_schmidt(np.ones(2), [1, 2])
    msg = "Inconsistent vector types: '<class 'numpy.ndarray'>' vs. '<class 'list'>'."
    assert str(excinfo.value) == msg


def test_gram_schmidt_type_error_ufl():
    """Check that mixing UFL expressions with other types raises a TypeError."""
    x = ufl.SpatialCoordinate(fd.UnitTriangleMesh())
    with pytest.raises(TypeError) as excinfo:
        gram_schmidt(x, [1, 2])
    msg = (
        "Inconsistent vector types:"
        " '<class 'ufl.core.expr.Expr'>' vs. '<class 'list'>'."
    )
    assert str(excinfo.value) == msg


def test_gram_schmidt_orthonormal_numpy(dim):
    """Check that normalised Gram-Schmidt produces an orthonormal basis."""
    v = np.random.rand(dim, dim)
    u = np.array(gram_schmidt(*v, normalise=True))
    assert np.allclose(u.transpose() @ u, np.eye(dim))


def test_gram_schmidt_nonorthonormal_numpy(dim):
    """Check that unnormalised Gram-Schmidt produces an orthogonal basis."""
    v = np.random.rand(dim, dim)
    u = gram_schmidt(*v, normalise=False)
    for i, ui in enumerate(u):
        for j, uj in enumerate(u):
            if i != j:
                assert np.isclose(np.dot(ui, uj), 0)


def test_basis_shape_error_numpy():
    """Check that construct_basis rejects multidimensional NumPy arrays."""
    with pytest.raises(ValueError) as excinfo:
        construct_basis(np.ones((1, 2)))
    msg = "Expected a vector, got an array of shape (1, 2)."
    assert str(excinfo.value) == msg


def test_basis_dim_error_numpy():
    """Check that construct_basis rejects unsupported dimensions."""
    with pytest.raises(ValueError) as excinfo:
        construct_basis(np.ones(0))
    msg = "Dimension 0 not supported."
    assert str(excinfo.value) == msg


def test_basis_ufl_type_error():
    """Check that construct_basis rejects objects that are not UFL expressions."""
    with pytest.raises(TypeError) as excinfo:
        construct_basis(fd.UnitTriangleMesh())
    msg = "Expected UFL Expr, not '<class 'firedrake.mesh.geometry.MeshGeometry'>'."
    assert str(excinfo.value) == msg


def test_basis_orthonormal_numpy(dim):
    """Check that construct_basis can produce an orthonormal basis."""
    u = np.array(construct_basis(np.random.rand(dim), normalise=True))
    assert np.allclose(u.transpose() @ u, np.eye(dim))


def test_basis_orthogonal_numpy(dim):
    """Check that construct_basis can produce an unnormalised orthogonal basis."""
    u = construct_basis(np.random.rand(dim), normalise=False)
    for i, ui in enumerate(u):
        for j, uj in enumerate(u):
            if i != j:
                assert np.isclose(np.dot(ui, uj), 0)
