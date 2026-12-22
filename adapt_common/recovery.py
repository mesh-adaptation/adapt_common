"""Module containing functions for recovering derivatives of Functions."""

import firedrake as fd
import ufl
from firedrake.petsc import PETSc

from adapt_common.math import construct_basis
from adapt_common.quality import QualityMeasure
from adapt_common.reduction import function_data_max
from adapt_common.transfer import clement_interpolant, clement_interpolant_boundary

__all__ = [
    "recover_gradient_l2",
    "recover_hessian",
    "recover_hessian_l2",
    "recover_hessian_clement",
    "recover_boundary_hessian",
]


@PETSc.Log.EventDecorator()
def recover_gradient(f, target_space=None, method="l2"):
    r"""Recover the gradient of a scalar or vector field using the specified method.

    :arg f: the scalar or vector field whose derivatives we seek to recover
    :type f: :class:`firedrake.function.Function`
    :kwarg target_space: the vector-valued function space to recover the gradient in
    :type target_space: :class:`firedrake.functionspaceimpl.FunctionSpace`
    :kwarg method: the recovery method to use
    :type method: str
    :returns: recovered gradient
    :rtype: :class:`firedrake.function.Function`
    """
    method = method.lower()
    if method == "l2":
        return recover_gradient_l2(f, target_space=target_space)
    elif method == "clement":
        return recover_gradient_clement(f, target_space=target_space)
    elif method == "zz":
        raise NotImplementedError("Zienkiewicz-Zhu recovery not yet implemented.")
    raise NotImplementedError(f"Gradient recovery method '{method}' not recognised.")


@PETSc.Log.EventDecorator()
def recover_gradient_l2(f, target_space=None, **kwargs):
    r"""Recover the gradient of a scalar or vector field using :math:`L^2` projection.

    :arg f: the scalar or vector field whose derivatives we seek to recover
    :type f: :class:`firedrake.function.Function`
    :kwarg target_space: the vector- or tensor-valued function space to recover the
        gradient in
    :type target_space: :class:`firedrake.functionspaceimpl.FunctionSpace`
    :returns: recovered gradient
    :rtype: :class:`firedrake.function.Function`

    Any other keyword arguments are passed to :func:`firedrake.projection.Project`.
    """
    if target_space is None:
        if not isinstance(f, fd.Function):
            val_err = (
                "If a target space is not provided then the input must be a Function."
            )
            raise ValueError(val_err)
        source_degree = f.ufl_element().degree()
        if source_degree <= 0:
            val_err = "Input Function must be at least degree 1."
            raise ValueError(val_err)
        target_degree = source_degree - 1
        mesh = f.function_space().mesh()
        rank = len(f.function_space().value_shape)
        family = "DG" if target_degree == 0 else "CG"
        if rank == 0:
            target_space = fd.VectorFunctionSpace(mesh, family, target_degree)
        elif rank == 1:
            target_space = fd.TensorFunctionSpace(
                mesh,
                family,
                target_degree,
                shape=(f.function_space().value_size, mesh.geometric_dimension),
            )
        else:
            val_err = (
                "L2 projection can only be used to compute gradients of scalar or"
                f" vector Functions, not Functions of rank {rank}."
            )
            raise ValueError(val_err)

    return fd.project(ufl.grad(f), target_space, **kwargs)


@PETSc.Log.EventDecorator()
def recover_gradient_clement(f, target_space=None):
    r"""
    Recover the gradient of a scalar field using Clement interpolation.

    Note that the field must be :math:`\mathbb P1`.

    :arg f: the scalar field whose derivatives we seek to recover
    :type f: :class:`firedrake.function.Function`
    :kwarg target_space: the vector-valued function space to recover the gradient in
    :type target_space: :class:`firedrake.functionspaceimpl.FunctionSpace`
    :returns: recovered gradient
    :rtype: :class:`firedrake.function.Function`
    """
    val_err = (
        "Clement interpolation can only be used to compute gradients of continuous"
        " Lagrange Functions of degree 1."
    )
    if not isinstance(f, fd.Function):
        raise ValueError(val_err)
    if f.ufl_element().family() != "Lagrange" or f.ufl_element().degree() != 1:
        raise ValueError(val_err)
    mesh = f.function_space().mesh()
    rank = len(f.ufl_shape)
    if rank > 1:
        raise ValueError(
            "Clement interpolation can only be used to compute gradients of scalar or"
            f" vector Functions, not Functions of rank {rank}."
        )

    # Recover gradient
    if target_space is None:
        target_space = [fd.VectorFunctionSpace, fd.TensorFunctionSpace][rank](
            mesh, "DG", 0
        )
    return clement_interpolant(fd.project(ufl.grad(f), target_space))


@PETSc.Log.EventDecorator()
def recover_hessian(f, target_space=None, method="mixed_l2", **kwargs):
    r"""
    Recover the gradient and Hessian of a scalar field using the specified method.

    :arg f: the scalar field whose derivatives we seek to recover
    :type f: :class:`firedrake.function.Function`
    :kwarg target_space: the tensor-valued function space to recover the Hessian in
    :type target_space: :class:`firedrake.functionspaceimpl.FunctionSpace`
    :kwarg method: the recovery method to use
    :type method: str
    :returns: recovered gradient and Hessian
    :rtype: tuple of two :class:`firedrake.function.Function`\s

    All other keyword arguments are passed to the chosen recovery method.
    """
    if len(f.ufl_shape) > 0:
        raise ValueError("recover_hessian only accepts scalar fields.")
    method = method.lower()
    if "l2" in method:
        mixed = "mixed" in method
        return recover_hessian_l2(f, target_space=target_space, mixed=mixed, **kwargs)
    elif method == "clement":
        return recover_hessian_clement(f, target_space=target_space, **kwargs)
    elif method == "zz":
        raise NotImplementedError("Zienkiewicz-Zhu recovery not yet implemented.")
    raise NotImplementedError(f"Recovery method '{method}' not recognised.")


@PETSc.Log.EventDecorator()
def _recover_hessian_l2_mixed(f, solver_parameters=None, target_space=None):
    mesh = ufl.domain.extract_unique_domain(f)
    if target_space is None:
        target_space = fd.TensorFunctionSpace(mesh, "CG", 1)
    rank = len(target_space.value_shape)
    if rank != 2:
        raise ValueError(f"Target space must be rank 2, not {rank}.")

    V = fd.VectorFunctionSpace(mesh, "CG", 1)
    W = V * target_space
    g, H = fd.TrialFunctions(W)
    phi, tau = fd.TestFunctions(W)
    sol = fd.Function(W)
    n = ufl.FacetNormal(mesh)

    a = (
        ufl.inner(tau, H) * ufl.dx
        + ufl.inner(ufl.div(tau), g) * ufl.dx
        - ufl.dot(g, ufl.dot(tau, n)) * ufl.ds
        - ufl.dot(ufl.avg(g), ufl.jump(tau, n)) * ufl.dS
        + ufl.inner(phi, g) * ufl.dx
    )
    L = (
        f * ufl.dot(phi, n) * ufl.ds
        + ufl.avg(f) * ufl.jump(phi, n) * ufl.dS
        - f * ufl.div(phi) * ufl.dx
    )
    if solver_parameters is None:
        solver_parameters = {
            "mat_type": "aij",
            "ksp_type": "gmres",
            "ksp_max_it": 20,
            "pc_type": "fieldsplit",
            "pc_fieldsplit_type": "schur",
            "pc_fieldsplit_0_fields": "1",
            "pc_fieldsplit_1_fields": "0",
            "pc_fieldsplit_schur_precondition": "selfp",
            "fieldsplit_0_ksp_type": "preonly",
            "fieldsplit_1_ksp_type": "preonly",
            "fieldsplit_1_pc_type": "gamg",
            "fieldsplit_1_mg_levels_ksp_max_it": 5,
        }
        if fd.COMM_WORLD.size == 1:
            solver_parameters["fieldsplit_0_pc_type"] = "ilu"
            solver_parameters["fieldsplit_1_mg_levels_pc_type"] = "ilu"
        else:
            solver_parameters["fieldsplit_0_pc_type"] = "bjacobi"
            solver_parameters["fieldsplit_0_sub_ksp_type"] = "preonly"
            solver_parameters["fieldsplit_0_sub_pc_type"] = "ilu"
            solver_parameters["fieldsplit_1_mg_levels_pc_type"] = "bjacobi"
            solver_parameters["fieldsplit_1_mg_levels_sub_ksp_type"] = "preonly"
            solver_parameters["fieldsplit_1_mg_levels_sub_pc_type"] = "ilu"
    fd.solve(a == L, sol, solver_parameters=solver_parameters)
    return sol.subfunctions


@PETSc.Log.EventDecorator()
def recover_hessian_l2(f, target_space=None, mixed=True, solver_parameters=None):
    r"""
    Recover the gradient and Hessian of a scalar field using :math:`L^2` projection.

    :arg f: the scalar field whose derivatives we seek to recover
    :type f: :class:`firedrake.function.Function`
    :kwarg target_space: the tensor-valued function space to recover the Hessian in
    :type target_space: :class:`firedrake.functionspaceimpl.FunctionSpace`
    :kwarg mixed: if `True`, solve the projection using a mixed formulation, otherwise
        apply one :math:`L^2` projection for the gradient and another for the Hessian
    :type mixed: bool
    :returns: recovered gradient and Hessian
    :rtype: tuple of two :class:`firedrake.function.Function`\s
    """
    if mixed:
        return _recover_hessian_l2_mixed(
            f, target_space=target_space, solver_parameters=solver_parameters
        )
    if target_space is None:
        mesh = ufl.domain.extract_unique_domain(f)
        target_space = fd.TensorFunctionSpace(mesh, "CG", 1)
    g = recover_gradient_l2(f, solver_parameters=solver_parameters)
    H = recover_gradient_l2(
        g, target_space=target_space, solver_parameters=solver_parameters
    )
    return g, H


@PETSc.Log.EventDecorator()
def recover_hessian_clement(f, target_space=None):
    r"""
    Recover the gradient and Hessian of a scalar field using two applications of
    Clement interpolation.

    Note that the field must be :math:`\mathbb P1`.

    :arg f: the scalar field whose derivatives we seek to recover
    :type f: :class:`firedrake.function.Function`
    :kwarg target_space: the tensor-valued function space to recover the Hessian in
    :type target_space: :class:`firedrake.functionspaceimpl.FunctionSpace`
    :returns: recovered gradient and Hessian
    :rtype: tuple of two :class:`firedrake.function.Function`\s
    """
    g = recover_gradient_clement(f)
    H = recover_gradient_clement(g, target_space=target_space)
    return g, H


@PETSc.Log.EventDecorator()
def recover_boundary_hessian(f, method="Clement", target_space=None, **kwargs):
    """
    Recover the Hessian of a scalar field on the domain boundary.

    :arg f: field to recover over the domain boundary
    :type f: :class:`firedrake.function.Function`
    :kwarg method: interpolation method, chosen from 'Clement' or 'L2'
    :type method: :class:`str`
    :kwarg target_space: the tensor-valued function space to recover the Hessian in
    :type target_space: :class:`firedrake.functionspaceimpl.FunctionSpace`
    :returns: recovered boundary Hessian
    :rtype: :class:`firedrake.function.Function`
    """

    mesh = ufl.domain.extract_unique_domain(f)
    d = mesh.topological_dimension
    assert d in (2, 3)

    # Apply Gram-Schmidt to get tangent vectors
    n = ufl.FacetNormal(mesh)
    ns = construct_basis(n)
    s = ns[1:]
    ns = ufl.as_vector(ns)

    # Setup
    P1 = fd.FunctionSpace(mesh, "CG", 1)
    P1_ten = target_space or fd.TensorFunctionSpace(mesh, "CG", 1)
    assert P1_ten.ufl_element().family() == "Lagrange"
    assert P1_ten.ufl_element().degree() == 1
    boundary_tag = kwargs.get("boundary_tag", "on_boundary")
    Hs = fd.TrialFunction(P1)
    v = fd.TestFunction(P1)
    l2_proj = [[fd.Function(P1) for i in range(d - 1)] for j in range(d - 1)]
    P0 = fd.FunctionSpace(mesh, "DG", 0)
    p1test = fd.TestFunction(P1)
    h = fd.Function(P0).interpolate(ufl.CellDiameter(mesh))
    h = fd.Constant(1 / function_data_max(h) ** 2)
    sp = {
        "ksp_type": "gmres",
        "ksp_gmres_restart": 20,
        "pc_type": "ilu",
    }

    if method == "mixed_L2":
        # Arbitrary value on domain interior
        a = v * Hs * ufl.dx
        L = v * h * ufl.dx

        # Hessian on boundary
        nullspace = fd.VectorSpaceBasis(constant=True)
        for j, s1 in enumerate(s):
            for i, s0 in enumerate(s):
                bcs = []
                for tag in mesh.facet_markers:
                    a_bc = v * Hs * ufl.ds(tag)
                    L_bc = (
                        -ufl.dot(s0, ufl.grad(v))
                        * ufl.dot(s1, ufl.grad(f))
                        * ufl.ds(tag)
                    )
                    bcs.append(fd.EquationBC(a_bc == L_bc, l2_proj[i][j], tag))
                fd.solve(
                    a == L,
                    l2_proj[i][j],
                    bcs=bcs,
                    nullspace=nullspace,
                    solver_parameters=sp,
                )

    elif method == "Clement":
        P0_vec = fd.VectorFunctionSpace(mesh, "DG", 0)
        p0test = fd.TestFunction(P0_vec)
        P0_ten = fd.TensorFunctionSpace(mesh, "DG", 0)
        P1_vec = fd.VectorFunctionSpace(mesh, "CG", 1)
        fa = QualityMeasure(mesh)("facet_area")

        source = fd.assemble(ufl.inner(p0test, ufl.grad(f)) / fa * ufl.ds)

        # Recover gradient
        c = clement_interpolant_boundary(source, target=P1_vec)

        # Recover Hessian
        H = clement_interpolant_boundary(
            fd.Function(P0_ten).interpolate(ufl.grad(c)),
            target=P1_ten,
        )

        # Compute tangential components
        for j, s1 in enumerate(s):
            for i, s0 in enumerate(s):
                l2_proj[i][j] = fd.Function(P1)
                l2_proj[i][j].dat.data_with_halos[:] = fd.assemble(
                    p1test * ufl.dot(ufl.dot(s0, H), s1) / fa * ufl.ds
                ).dat.data_with_halos
                # TODO: Avoid accessing .dat.data_with_halos (#131)
    else:
        raise ValueError(
            f"Recovery method '{method}' not supported for Hessians on the boundary."
        )

    # Construct tensor field
    Hbar = fd.Function(P1_ten)
    if d == 2:
        Hsub = fd.Function(P1).interpolate(abs(l2_proj[0][0]))
        H = ufl.as_matrix([[h, 0], [0, Hsub]])
    else:
        fs = fd.TensorFunctionSpace(mesh, "CG", 1, shape=(2, 2))
        Hsub = fd.Function(fs)
        Hsub.interpolate(
            ufl.as_matrix(
                [[l2_proj[0][0], l2_proj[0][1]], [l2_proj[1][0], l2_proj[1][1]]]
            )
        )

        # Enforce SPD: take the matrix absolute value |B| of the symmetric part of
        # Hsub. For a 2x2 symmetric matrix we have the closed form
        #  |B| = (B @ B + sqrt(det(B @ B)) * I) / sqrt(tr(B @ B) + 2 * sqrt(det(B @ B)))
        B = 0.5 * (Hsub + ufl.transpose(Hsub))
        Bsq = ufl.dot(B, B)
        sqrt_det = ufl.sqrt(ufl.det(Bsq))
        abs_B = (Bsq + sqrt_det * ufl.Identity(2)) / ufl.sqrt(
            ufl.tr(Bsq) + 2 * sqrt_det
        )
        Hsub.interpolate(abs_B)
        # TODO: Could this be supported using RiemannianMetric.enforce_spd? (#131)

        # Construct Hessian
        H = ufl.as_matrix(
            [[h, 0, 0], [0, Hsub[0, 0], Hsub[0, 1]], [0, Hsub[1, 0], Hsub[1, 1]]]
        )

    # Arbitrary value on domain interior
    sigma = fd.TrialFunction(P1_ten)
    tau = fd.TestFunction(P1_ten)
    a = ufl.inner(tau, sigma) * ufl.dx
    L = ufl.inner(tau, h * ufl.Identity(d)) * ufl.dx

    # Boundary values imposed as in [Loseille et al. 2011]
    a_bc = ufl.inner(tau, sigma) * ufl.ds
    L_bc = ufl.inner(tau, ufl.dot(ufl.transpose(ns), ufl.dot(H, ns))) * ufl.ds
    bcs = fd.EquationBC(a_bc == L_bc, Hbar, boundary_tag)
    fd.solve(a == L, Hbar, bcs=bcs, solver_parameters=sp)
    return Hbar
