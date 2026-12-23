"""
Test mesh-to-mesh transfer (interpolation and projection) driver functions.
"""

import firedrake as fd
import numpy as np
import pytest
import ufl

from adapt_common.transfer import _supermesh_project, project, transfer
from adapt_common.utility import cofunction2function, function2cofunction

METHODS = ["interpolate", "project"]


@pytest.fixture
def source_mesh():
    return fd.UnitSquareMesh(4, 4, diagonal="left")


@pytest.fixture
def target_mesh():
    return fd.UnitSquareMesh(4, 5, diagonal="right")


@pytest.fixture(params=METHODS)
def method(request):
    return request.param


def sinusoid(mesh):
    x, y = ufl.SpatialCoordinate(mesh)
    return ufl.sin(ufl.pi * x) * ufl.sin(ufl.pi * y)


def check_conservation(source, target, tol=1.0e-08):
    return np.isclose(
        fd.assemble(source * ufl.dx), fd.assemble(target * ufl.dx), atol=tol
    )


def check_no_new_extrema(source, target, tol=1.0e-08):
    return (target.dat.data.max() <= source.dat.data.max() + tol) and (
        target.dat.data.min() >= source.dat.data.min() - tol
    )


def check_adjoint_consistency(source, target, test_function, method):
    """
    Check that a cofunction transfer is the adjoint of the primal transfer in the
    opposite direction, i.e. :math:`\\langle T^*s, v\\rangle = \\langle s, Tv\\rangle`
    for all :math:`v` in the target space.
    """
    for i, vt in enumerate(test_function.subfunctions):
        vt.interpolate(sinusoid(vt.function_space().mesh()) + i)
    transferred = fd.Function(source.function_space().dual())
    transfer(test_function, transferred, method)
    lhs = sum(
        np.dot(t.dat.data_ro, v.dat.data_ro)
        for t, v in zip(target.subfunctions, test_function.subfunctions, strict=True)
    )
    rhs = sum(
        np.dot(s.dat.data_ro, v.dat.data_ro)
        for s, v in zip(source.subfunctions, transferred.subfunctions, strict=True)
    )
    assert np.isclose(lhs, rhs)


def mixed_sinusoid(space, mesh):
    f = fd.Function(space)
    f1, f2 = f.subfunctions
    f1.interpolate(sinusoid(mesh))
    f2.interpolate(-sinusoid(mesh))
    return f


# ---------------------------------------------------------------------------
# Error cases
# ---------------------------------------------------------------------------


def test_method_typo_error(source_mesh, target_mesh):
    Vs = fd.FunctionSpace(source_mesh, "CG", 1)
    Vt = fd.FunctionSpace(target_mesh, "CG", 1)
    msg = "Invalid transfer method: proj. Options are 'interpolate' and 'project'."
    with pytest.raises(ValueError, match=msg):
        transfer(fd.Function(Vs), fd.Function(Vt), transfer_method="proj")


def test_notimplemented_error(source_mesh, target_mesh, method):
    Vs = fd.FunctionSpace(source_mesh, "CG", 1)
    Vt = fd.FunctionSpace(target_mesh, "CG", 1)
    msg = f"Can only currently {method} Functions and Cofunctions."
    with pytest.raises(NotImplementedError, match=msg):
        transfer(2 * fd.Function(Vs), Vt, method)


def test_primal_dual_inconsistency_error(source_mesh, target_mesh):
    Vs = fd.FunctionSpace(source_mesh, "CG", 1)
    Vt = fd.FunctionSpace(target_mesh, "CG", 1).dual()
    msg = "Spaces must be both primal or both dual."
    with pytest.raises(ValueError, match=msg):
        transfer(fd.Function(Vs), fd.Function(Vt))


@pytest.mark.parametrize("adjoint", [False, True], ids=["primal", "adjoint"])
def test_no_sub_source_space(source_mesh, target_mesh, method, adjoint):
    Vs = fd.FunctionSpace(source_mesh, "CG", 1)
    Vt = fd.FunctionSpace(target_mesh, "CG", 1)
    Vt = Vt * Vt
    if adjoint:
        source, target = fd.Cofunction(Vs.dual()), fd.Cofunction(Vt.dual())
    else:
        source, target = fd.Function(Vs), fd.Function(Vt)
    msg = "Target space has multiple components but source space does not."
    with pytest.raises(ValueError, match=msg):
        transfer(source, target, method)


@pytest.mark.parametrize("adjoint", [False, True], ids=["primal", "adjoint"])
def test_no_sub_target_space(source_mesh, target_mesh, method, adjoint):
    Vs = fd.FunctionSpace(source_mesh, "CG", 1)
    Vt = fd.FunctionSpace(target_mesh, "CG", 1)
    Vs = Vs * Vs
    if adjoint:
        source, target = fd.Cofunction(Vs.dual()), fd.Cofunction(Vt.dual())
    else:
        source, target = fd.Function(Vs), fd.Function(Vt)
    msg = "Source space has multiple components but target space does not."
    with pytest.raises(ValueError, match=msg):
        transfer(source, target, method)


def test_wrong_number_sub_spaces(source_mesh, target_mesh, method):
    P1 = fd.FunctionSpace(source_mesh, "CG", 1)
    P0 = fd.FunctionSpace(target_mesh, "DG", 0)
    Vs = P1 * P1 * P1
    Vt = P0 * P0
    msg = "Inconsistent numbers of components in source and target spaces: 3 vs. 2."
    with pytest.raises(ValueError, match=msg):
        transfer(fd.Function(Vs), fd.Function(Vt), method)


def test_lumping_space_error(source_mesh):
    P0 = fd.FunctionSpace(source_mesh, "DG", 0)
    msg = "Mass lumping is not recommended for spaces other than P1."
    with pytest.raises(ValueError, match=msg):
        _supermesh_project(fd.Function(P0), fd.Function(P0), bounded=True)


# ---------------------------------------------------------------------------
# Same space
# ---------------------------------------------------------------------------


def test_transfer_same_space(source_mesh, method):
    Vs = fd.FunctionSpace(source_mesh, "CG", 1)
    source = fd.Function(Vs).interpolate(sinusoid(source_mesh))
    target = fd.Function(Vs)
    transfer(source, target, method)
    assert np.isclose(fd.errornorm(source, target), 0)


def test_transfer_same_space_adjoint(source_mesh, method):
    Vs = fd.FunctionSpace(source_mesh, "CG", 1)
    expected = fd.Function(Vs).interpolate(sinusoid(source_mesh))
    target = fd.Cofunction(Vs.dual())
    transfer(function2cofunction(expected), target, method)
    assert np.isclose(fd.errornorm(expected, cofunction2function(target)), 0, atol=1e-6)


def test_transfer_same_space_mixed(source_mesh, method):
    P1 = fd.FunctionSpace(source_mesh, "CG", 1)
    Vs = P1 * P1
    source = mixed_sinusoid(Vs, source_mesh)
    target = fd.Function(Vs)
    transfer(source, target, method)
    assert np.isclose(fd.errornorm(source, target), 0)


def test_transfer_same_space_mixed_adjoint(source_mesh, method):
    P1 = fd.FunctionSpace(source_mesh, "CG", 1)
    Vs = P1 * P1
    expected = mixed_sinusoid(Vs, source_mesh)
    target = fd.Cofunction(Vs.dual())
    transfer(function2cofunction(expected), target, method)
    assert np.isclose(fd.errornorm(expected, cofunction2function(target)), 0, atol=1e-6)


# ---------------------------------------------------------------------------
# Same mesh
# ---------------------------------------------------------------------------


def test_transfer_same_mesh(source_mesh, method):
    Vs = fd.FunctionSpace(source_mesh, "CG", 1)
    Vt = fd.FunctionSpace(source_mesh, "DG", 0)
    source = fd.Function(Vs).interpolate(sinusoid(source_mesh))
    target = fd.Function(Vt)
    transfer(source, target)
    expected = fd.Function(Vt)
    getattr(expected, method)(source)
    assert np.isclose(fd.errornorm(expected, target), 0)


# NOTE: The adjoint tests go from DG0 to CG1 cofunctions because the adjoint of
#       interpolation is only well defined if the primal operator (CG1 to DG0) is.
#       Interpolating DG0 to CG1 is ambiguous at cell boundaries, so the adjoint does
#       not match.


def test_transfer_same_mesh_adjoint(source_mesh, method):
    Vs = fd.FunctionSpace(source_mesh, "DG", 0)
    Vt = fd.FunctionSpace(source_mesh, "CG", 1)
    source = fd.Cofunction(Vs.dual())
    source.dat.data[:] = np.arange(source.dat.data.size) + 1.0
    target = fd.Cofunction(Vt.dual())
    transfer(source, target, method)
    check_adjoint_consistency(source, target, fd.Function(Vt), method)


def test_transfer_same_mesh_mixed(source_mesh, method):
    P1 = fd.FunctionSpace(source_mesh, "CG", 1)
    P0 = fd.FunctionSpace(source_mesh, "DG", 0)
    Vs = P1 * P1
    Vt = P0 * P0
    source = mixed_sinusoid(Vs, source_mesh)
    target = fd.Function(Vt)
    transfer(source, target)
    expected = fd.Function(Vt)
    for e, s in zip(expected.subfunctions, source.subfunctions, strict=True):
        getattr(e, method)(s)
    assert np.isclose(fd.errornorm(expected, target), 0)


def test_transfer_same_mesh_mixed_adjoint(source_mesh, method):
    P0 = fd.FunctionSpace(source_mesh, "DG", 0)
    P1 = fd.FunctionSpace(source_mesh, "CG", 1)
    Vs = P0 * P0
    Vt = P1 * P1
    source = fd.Cofunction(Vs.dual())
    for i, s in enumerate(source.subfunctions):
        s.dat.data[:] = (i + 1) * (np.arange(s.dat.data.size) + 1.0)
    target = fd.Cofunction(Vt.dual())
    transfer(source, target, method)
    check_adjoint_consistency(source, target, fd.Function(Vt), method)


# ---------------------------------------------------------------------------
# Supermesh projection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("same_mesh", [True, False], ids=["same_mesh", "diff_mesh"])
@pytest.mark.parametrize("same_degree", [True, False], ids=["P1", "P0"])
def test_supermesh_project(source_mesh, target_mesh, same_mesh, same_degree):
    tol = 1.0e-07
    Vs = fd.FunctionSpace(source_mesh, "CG", 1)
    source = fd.Function(Vs).interpolate(sinusoid(source_mesh))
    mesh = source_mesh if same_mesh else target_mesh
    Vt = fd.FunctionSpace(mesh, "DG", 1 if same_degree else 0)
    target = fd.Function(Vt)
    _supermesh_project(source, target, bounded=False)
    expected = fd.Function(Vt).project(source)
    # TODO: The tolerance should be tighter; requires the same implementation as in
    #       SupermeshProjector (animate#123)
    assert fd.errornorm(target, expected) < tol
    assert check_conservation(source, target, tol=tol)


@pytest.mark.parametrize("same_mesh", [True, False], ids=["same_mesh", "diff_mesh"])
def test_mass_lumping(source_mesh, target_mesh, same_mesh):
    tol = 1.0e-08
    Vs = fd.FunctionSpace(source_mesh, "CG", 1)
    source = fd.Function(Vs).interpolate(sinusoid(source_mesh))
    Vt = fd.FunctionSpace(source_mesh if same_mesh else target_mesh, "CG", 1)
    target = fd.Function(Vt)
    project(source, target, bounded=True)
    assert check_conservation(source, target, tol=tol)
    assert check_no_new_extrema(source, target, tol=tol)
