"""Module containing functions for transferring fields between function spaces."""

import firedrake as fd
import ufl
from firedrake.functionspaceimpl import WithGeometry
from firedrake.petsc import PETSc
from firedrake.supermeshing import assemble_mixed_mass_matrix
from petsc4py import PETSc as petsc4py

from adapt_common.mesh import _boundary_submesh, patch_volume
from adapt_common.utility import (
    assemble_mass_matrix,
    cofunction2function,
    function2cofunction,
    get_function_space,
)

__all__ = [
    "clement_interpolant",
    "clement_interpolant_boundary",
    "transfer",
    "interpolate",
    "project",
]


def _process_source(source):
    """Process and validate the source function.

    :arg source: the source function or cofunction
    :type source: :class:`firedrake.function.Function` or
        :class:`firedrake.cofunction.Cofunction`
    :return: the source function space
    :rtype: :class:`firedrake.functionspace.FunctionSpace`
    """
    if isinstance(source, fd.Cofunction):
        Vs = source.function_space().dual()
    elif isinstance(source, fd.Function):
        Vs = source.function_space()
    else:
        type_err = f"Expected Cofunction or Function, got '{type(source)}'."
        raise TypeError(type_err)

    element = Vs.ufl_element()
    if not (element.family() == "Discontinuous Lagrange" and element.degree() == 0):
        val_err = "Source function provided must be from a P0 space."
        raise ValueError(val_err)
    return Vs


def _process_target(source_space, target):
    """Process and validate the target function or function space.

    When `target` is None, the target's shape is inferred from the source space.

    :arg source_space: the function space used for the source function
    :type source_space: :class:`firedrake.functionspaceimpl.FunctionSpace`
    :arg target: the target function, function space, cofunction, dual space, or None
    :type target: :class:`firedrake.function.Function`,
        :class:`firedrake.functionspaceimpl.FunctionSpace`,
        :class:`firedrake.cofunction.Counction`,
        :class:`firedrake.functionspaceimpl.FiredrakeDualSpace`, or None
    :return: the target function and whether the user requested a cofunction target
    :rtype: tuple[:class:`firedrake.function.Function`, bool]
    """
    is_cofunction = False
    rank = len(source_space.value_shape)
    mesh = source_space.mesh()

    if isinstance(target, fd.Function):
        Vt = target.function_space()
    elif isinstance(target, fd.Cofunction):
        target = cofunction2function(target)
        Vt = target.function_space()
        is_cofunction = True
    elif isinstance(target, fd.functionspaceimpl.FiredrakeDualSpace):
        target = fd.Function(target.dual())
        Vt = target.function_space()
        is_cofunction = True
    elif isinstance(target, fd.functionspaceimpl.WithGeometry):
        target = fd.Function(target)
        Vt = target.function_space()
    elif target is None:
        Vt = get_function_space(mesh, "CG", 1, source_space.value_shape)
        target = fd.Function(Vt)
    else:
        type_err = f"Unexpected target type '{type(target)}'."
        raise TypeError(type_err)

    # Validate that Vt is a P1 Lagrange space
    element = Vt.ufl_element()
    if not (element.family() == "Lagrange" and element.degree() == 1):
        val_err = "Target space provided must be P1."
        raise ValueError(val_err)

    # Validate rank consistency
    value_shape = getattr(Vt, "value_shape", ())
    if rank != len(value_shape):
        val_err = f"Rank-{rank} input inconsistent with target space."
        raise ValueError(val_err)

    # Ensure meshes match
    if Vt.mesh() != mesh:
        val_err = "Target function mesh inconsistent with source function mesh."
        raise ValueError(val_err)

    return target, is_cofunction


@PETSc.Log.EventDecorator()
def clement_interpolant(source, target=None):
    r"""Compute the Clement interpolant of a :math:`\mathbb P0` source field.

    i.e. take the volume average over neighbouring cells at each vertex. This is
    equivalent to a lumped projection from :math:`\mathbb P0` to :math:`\mathbb P1`. See
    :cite:`Clement:1975`.

    When `target` is None, the target's shape is inferred from the source space. If the
    user requested a dual/cofunction target, a Cofunction will be returned; otherwise a
    Function is returned.

    :arg source: the :math:`\mathbb P0` source field or dual equivalent
    :type source: :class:`firedrake.function.Function` or
        :class:`firedrake.cofunction.Cofunction`
    :arg target: the target function, function space, cofunction, dual space, or None
    :type target: :class:`firedrake.function.Function`,
        :class:`firedrake.functionspaceimpl.FunctionSpace`,
        :class:`firedrake.cofunction.Counction`,
        :class:`firedrake.functionspaceimpl.FiredrakeDualSpace`, or None
    :return: the interpolated :math:`\mathbb P1` field
    :rtype: :class:`firedrake.function.Function` or
        :class:`firedrake.cofunction.Cofunction`
    """
    if isinstance(source, fd.Cofunction):
        source = cofunction2function(source)
    Vs = _process_source(source)
    mesh = Vs.mesh()
    target, is_cofunction = _process_target(Vs, target)

    # Take the weighted average of the source function over the neighbouring cells
    target.interpolate(ufl.CellVolume(mesh) * source, access=fd.INC)

    # Divide by the volume of the patch of neighbouring cells
    target.interpolate(target / patch_volume(mesh))

    # Map back to Cofunction, if one is requested or was passed originally
    if is_cofunction:
        return function2cofunction(target)
    return target


@PETSc.Log.EventDecorator()
def clement_interpolant_boundary(source, target=None, surface_id=None):
    r"""Compute the Clement interpolant of a :math:`\mathbb P0` source field on the
    domain boundary.

    i.e. take the volume average over neighbouring boundary facets at each vertex.
    This is done by constructing a submesh of the boundary facets, applying the
    volume :func:`clement_interpolant` on that submesh (where each boundary facet
    is a cell, so corner elements are single-valued), and interpolating the result
    back onto the volume mesh.

    When `target` is None, the target's shape is inferred from the source space. If the
    user requested a dual/cofunction target, a Cofunction will be returned; otherwise a
    Function is returned.

    :arg source: the :math:`\mathbb P0` source field or dual equivalent
    :type source: :class:`firedrake.function.Function` or
        :class:`firedrake.cofunction.Cofunction`
    :arg target: the target function, function space, cofunction, dual space, or None
    :type target: :class:`firedrake.function.Function`,
        :class:`firedrake.functionspaceimpl.FunctionSpace`,
        :class:`firedrake.cofunction.Counction`,
        :class:`firedrake.functionspaceimpl.FiredrakeDualSpace`, or None
    :kwarg surface_id: boundary facet marker to interpolate over, or None for all
        exterior facets ("on_boundary")
    :type surface_id: str or tuple[int]
    :return: the interpolated :math:`\mathbb P1` field
    :rtype: :class:`firedrake.function.Function` or
        :class:`firedrake.cofunction.Cofunction`
    """
    if isinstance(source, fd.Cofunction):
        source = cofunction2function(source)
    Vs = _process_source(source)
    mesh = Vs.mesh()
    target, is_cofunction = _process_target(Vs, target)
    rank = len(Vs.value_shape)
    if rank not in (0, 1, 2):
        raise ValueError(f"Rank-{rank} tensors are not supported.")

    # Transfer the source onto a P0 space on the boundary submesh, where each
    # boundary facet is a cell
    submesh = _boundary_submesh(mesh, surface_id)
    source_sub = fd.Function(get_function_space(submesh, "DG", 0, Vs.value_shape))
    source_sub.interpolate(source)

    # Volume Clement interpolant on the submesh gives a P1 field on the boundary
    target_sub = clement_interpolant(source_sub)

    # Interpolate back onto the P1 target on the volume mesh. Degrees of freedom not
    # defined on the submesh are left unchanged, so zero the target first; the
    # interpolation is evaluated per parent cell, so boundary-adjacent cells
    # leak submesh values into interior dofs - mask with a boundary indicator
    target.assign(0)
    target.interpolate(target_sub, allow_missing_dofs=True)
    P1 = fd.FunctionSpace(mesh, "Lagrange", 1)
    indicator = fd.Function(P1)
    fd.DirichletBC(P1, 1, "on_boundary").apply(indicator)
    target.interpolate(target * indicator)

    # Map back to Cofunction, if one is requested or was passed originally
    if is_cofunction:
        return function2cofunction(target)
    return target


@PETSc.Log.EventDecorator()
def transfer(source, target_space, transfer_method="project", **kwargs):
    r"""
    Overload functions :func:`firedrake.interpolation.interpolate` and
    :func:`firedrake.projection.project` to account for the case of two mixed
    function spaces defined on different meshes and for the adjoint interpolation
    operator when applied to :class:`firedrake.cofunction.Cofunction`\s.

    Note that the "interpolate" option works straightforwardly with MPI parallelism,
    whereas the "project" option can be difficult to set up to make use of this.

    :arg source: the function to be transferred
    :type source: :class:`firedrake.function.Function` or
        :class:`firedrake.cofunction.Cofunction`
    :arg target_space: the function space which we seek to transfer onto, or the
        function or cofunction to use as the target
    :type target_space: :class:`firedrake.functionspaceimpl.FunctionSpace`,
        :class:`firedrake.function.Function` or :class:`firedrake.cofunction.Cofunction`
    :kwarg transfer_method: the method to use for the transfer. Options are
        "interpolate" (default) and "project"
    :type transfer_method: str
    :returns: the transferred function
    :rtype: :class:`firedrake.function.Function` or
        :class:`firedrake.cofunction.Cofunction`

    Extra keyword arguments are passed to :func:`firedrake.interpolation.interpolate` or
        :func:`firedrake.projection.project`.
    """
    if transfer_method not in ("interpolate", "project"):
        raise ValueError(
            f"Invalid transfer method: {transfer_method}."
            " Options are 'interpolate' and 'project'."
        )
    if not isinstance(source, (fd.Function, fd.Cofunction)):
        raise NotImplementedError(
            f"Can only currently {transfer_method} Functions and Cofunctions."
        )
    if isinstance(target_space, WithGeometry):
        target = fd.Function(target_space)
    elif isinstance(target_space, (fd.Cofunction, fd.Function)):
        target = target_space
    else:
        raise TypeError(
            "Second argument must be a FunctionSpace, Function, or Cofunction."
        )
    if transfer_method == "interpolate":
        return interpolate(source, target, **kwargs)
    else:
        return project(source, target, **kwargs)


def _validate_consistent_spaces(Vs, Vt):
    if Vs._dual != Vt._dual:
        raise ValueError("Spaces must be both primal or both dual.")
    if hasattr(Vs, "num_sub_spaces"):
        if not hasattr(Vt, "num_sub_spaces"):
            raise ValueError(
                "Source space has multiple components but target space does not."
            )
        if Vs.num_sub_spaces() != Vt.num_sub_spaces():
            raise ValueError(
                "Inconsistent numbers of components in source and target spaces:"
                f" {Vs.num_sub_spaces()} vs. {Vt.num_sub_spaces()}."
            )
    elif hasattr(Vt, "num_sub_spaces"):
        raise ValueError(
            "Target space has multiple components but source space does not."
        )


@PETSc.Log.EventDecorator()
def interpolate(source, target, **kwargs):
    r"""
    Overload function :func:`firedrake.interpolation.interpolate` to account for the
    case of two mixed function spaces defined on different meshes and for the adjoint
    interpolation operator when applied to :class:`firedrake.cofunction.Cofunction`\s.

    :arg source: the function or cofunction to be transferred
    :type source: :class:`firedrake.function.Function` or
        :class:`firedrake.cofunction.Cofunction`
    :arg target: the function or cofunction to use as the target, which is modified in
        place
    :type target: :class:`firedrake.function.Function` or
        :class:`firedrake.cofunction.Cofunction`

    Extra keyword arguments are passed to :func:`firedrake.interpolation.interpolate`
    """
    _validate_consistent_spaces(source.function_space(), target.function_space())
    if hasattr(target.function_space(), "num_sub_spaces"):
        for s, t in zip(source.subfunctions, target.subfunctions, strict=True):
            t.interpolate(s, **kwargs)
    else:
        target.interpolate(source, **kwargs)


# TODO: Reimplement by introducing a LumpedSupermeshProjector subclass of
#       firedrake.projection.SupermeshProjector (#123)
# TODO: Implement minimal diffusion correction (#124)
def _supermesh_project(source, target, bounded=False):
    Vs = source.function_space()
    Vt = target.function_space()
    element_t = Vt.ufl_element()
    if bounded and (element_t.family(), element_t.degree()) != ("Lagrange", 1):
        raise ValueError("Mass lumping is not recommended for spaces other than P1.")

    # Create a linear system using the lumped mass matrix for the target space
    mixed_mass = assemble_mixed_mass_matrix(Vs, Vt)
    ksp = petsc4py.KSP().create()
    ksp.setOperators(assemble_mass_matrix(Vt, lumped=bounded))

    # Solve the linear system
    with source.dat.vec_ro as s, target.dat.vec_wo as t:
        rhs = t.copy()
        mixed_mass.mult(s, rhs)
        ksp.solve(rhs, t)


@PETSc.Log.EventDecorator()
def project(source, target, bounded=False, **kwargs):
    r"""
    Overload :func:`firedrake.projection.project` to account for the case of mixed
    function spaces and handle dual Functions, with a bounded option.

    For details on the approach for achieving boundedness through mass lumping and
    post-processing, see :cite:`Farrell:2009`.

    :arg source: the function or cofunction to be transferred
    :type source: :class:`firedrake.function.Function` or
        :class:`firedrake.cofunction.Cofunction`
    :arg target: the function or cofunction to transfer onto, which is modified in
        place
    :type target: :class:`firedrake.function.Function` or
        :class:`firedrake.cofunction.Cofunction`
    :kwarg bounded: apply mass lumping to the mass matrix to ensure boundedness
    :type bounded: :class:`bool`

    Extra keyword arguments are passed to :func:`firedrake.projection.project`.
    """
    _validate_consistent_spaces(source.function_space(), target.function_space())
    if not source.function_space()._dual:
        for s, t in zip(source.subfunctions, target.subfunctions, strict=True):
            if bounded:
                _supermesh_project(s, t, bounded=True)
            else:
                t.project(s, **kwargs)
    else:
        for s, t in zip(source.subfunctions, target.subfunctions, strict=True):
            sf = cofunction2function(s)
            tf = cofunction2function(t)
            Vs = sf.function_space()
            ksp = petsc4py.KSP().create()
            ksp.setOperators(assemble_mass_matrix(Vs, lumped=bounded))
            mixed_mass = assemble_mixed_mass_matrix(Vs, tf.function_space())
            with sf.dat.vec_ro as vs, tf.dat.vec_wo as vt:
                residual = vs.copy()
                ksp.solveTranspose(vs, residual)
                mixed_mass.mult(residual, vt)  # NOTE: already transposed above
            t.dat.data_with_halos[:] = tf.dat.data_with_halos
