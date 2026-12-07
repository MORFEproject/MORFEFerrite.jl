"""
	steady_state.jl — Newton iteration for the steady incompressible NSE.

Solves the dimensional steady Navier-Stokes equations at Reynolds number Re₀
in physical units (D = 0.1 m, U_mean = 1 m/s, ρ = 1, ν = D/Re₀):

	(D/Re₀) ∫ ∇v:∇u dΩ + ∫ v·(u·∇u) dΩ - ∫ (∇·v) p dΩ = 0   ∀v (momentum)
	∫ q (∇·u) dΩ = 0                                              ∀q (incompressibility)

using Newton–Raphson iteration in the full DOF space (velocity + pressure).

Residual and consistent tangent are assembled per element at each iteration.
The reduced (free-DOF) linear system is solved with KLU sparse direct.

Convective Jacobian includes BOTH terms:
	dN/du [φ^l] = ∫ φ^i · [(φ^l·∇)u + (u·∇)φ^l] dΩ
"""

using Ferrite
using LinearAlgebra
using SparseArrays
using KLU

# ─────────────────────────────────────────────────────────────────────────────
# Element-level assembly
# ─────────────────────────────────────────────────────────────────────────────

"""
	_assemble_element!(Ke, Re_e, u_e, p_e, velocity_cell_values, pressure_cell_values, dof_range_u, dof_range_p, Re0)

Compute element Jacobian `Ke` and residual `Re_e` for the steady NSE at `Re0`.

Quadrature loop fills three blocks:
  • vel–vel  : viscous + convective tangent (two terms)
  • vel–pres : −G^T  (pressure gradient term in momentum)
  • pres–vel :  G    (divergence constraint)
"""
function _assemble_element!(
        Ke, Re_e,
        u_e, p_e,
        velocity_cell_values, pressure_cell_values,
        dof_range_u, dof_range_p,
        Re0::Float64,
        reference_length::Float64
)
    fill!(Ke, 0.0)
    fill!(Re_e, 0.0)

    n_vel = length(dof_range_u)
    n_pres = length(dof_range_p)
    inv_Re = reference_length / Re0

    for q in 1:getnquadpoints(velocity_cell_values)
        dΩ = getdetJdV(velocity_cell_values, q)

        # Current field values at QP
        u_q = function_value(velocity_cell_values, q, u_e)   # Vec{2}
        ∇u_q = function_gradient(velocity_cell_values, q, u_e) # Tensor{2,2}: [i,j] = ∂_j u_i
        p_q = function_value(pressure_cell_values, q, p_e)   # Float64

        # ── Velocity rows ─────────────────────────────────────────────
        for i in 1:n_vel
            ri = dof_range_u[i]
            φᵢ = shape_value(velocity_cell_values, q, i)   # Vec{2}
            ∇φᵢ = shape_gradient(velocity_cell_values, q, i)   # Tensor{2,2}
            divφᵢ = tr(∇φᵢ)                          # scalar div(φ_i) = ∂_x u_x + ∂_y u_y

            # Residual
            Re_e[ri] += (
                2 * inv_Re * (symmetric(∇φᵢ) ⊡ symmetric(∇u_q))   # viscous:     2ν ε(φᵢ):ε(u)
                +
                φᵢ ⋅ (∇u_q ⋅ u_q)                                # convective:  φᵢ · (u·∇u)
                -
                divφᵢ * p_q                                        # pressure:   −div(φᵢ) p
            ) * dΩ

            # vel–vel Jacobian block
            for j in 1:n_vel
                rj = dof_range_u[j]
                φⱼ = shape_value(velocity_cell_values, q, j)
                ∇φⱼ = shape_gradient(velocity_cell_values, q, j)

                Ke[ri, rj] += (
                    2 * inv_Re * (symmetric(∇φᵢ) ⊡ symmetric(∇φⱼ))   # viscous tangent: 2ν ε(φᵢ):ε(φⱼ)
                    + φᵢ ⋅ (∇u_q ⋅ φⱼ)                                # (φ^j·∇)u :  convective by trial fn
                    + φᵢ ⋅ (∇φⱼ ⋅ u_q)                                # (u·∇)φ^j :  advection  of trial fn
                ) * dΩ
            end

            # vel–pres Jacobian block (−G^T)
            for m in 1:n_pres
                rm = dof_range_p[m]
                ψₘ = shape_value(pressure_cell_values, q, m)
                Ke[ri, rm] -= divφᵢ * ψₘ * dΩ   # −div(φᵢ) ψₘ
            end
        end

        # ── Pressure rows (divergence constraint) ─────────────────────
        divu_q = tr(∇u_q)   # ∇·u at QP
        for m in 1:n_pres
            rm = dof_range_p[m]
            ψₘ = shape_value(pressure_cell_values, q, m)

            # Residual
            Re_e[rm] += ψₘ * divu_q * dΩ

            # pres–vel Jacobian block (G)
            for j in 1:n_vel
                rj = dof_range_u[j]
                divφⱼ = tr(shape_gradient(velocity_cell_values, q, j))
                Ke[rm, rj] += ψₘ * divφⱼ * dΩ
            end
        end
    end
end

# ─────────────────────────────────────────────────────────────────────────────
# Global assembly
# ─────────────────────────────────────────────────────────────────────────────

"""
	assemble_steady_nse!(K, R, s_full, fom, Re0)

Fill `K` (tangent) and `R` (residual) from the current full-DOF solution `s_full`.
Both `K` and `R` must be pre-allocated (e.g. via `allocate_matrix(dof_handler)` and `zeros`).
"""
function assemble_steady_nse!(K, R, s_full, fom, Re0::Float64)
    fill!(K, 0.0)
    fill!(R, 0.0)

    n_dpc = ndofs_per_cell(fom.dof_handler)
    Ke = zeros(n_dpc, n_dpc)
    Re_e = zeros(n_dpc)

    asm = start_assemble(K, R)

    for element in CellIterator(fom.dof_handler)
        reinit!(fom.velocity_cell_values, element)
        reinit!(fom.pressure_cell_values, element)

        dofs = celldofs(element)
        u_e = s_full[dofs[fom.dof_range_u]]
        p_e = s_full[dofs[fom.dof_range_p]]

        _assemble_element!(
            Ke, Re_e, u_e, p_e,
            fom.velocity_cell_values, fom.pressure_cell_values,
            fom.dof_range_u, fom.dof_range_p,
            Re0,
            fom.reference_length
        )

        assemble!(asm, dofs, Ke, Re_e)
    end
end

# ─────────────────────────────────────────────────────────────────────────────
# Newton iteration
# ─────────────────────────────────────────────────────────────────────────────

"""
	solve_steady_state(fom; Re0, tol = 1e-10, max_iter = 30, s_init = nothing)
	-> (u0_free, p0_free, s_full, converged)

Newton–Raphson solver for the steady NSE at Reynolds number `Re0`.

Returns:
  u0_free  — free-DOF velocity perturbation base flow (length n_u_free)
  p0_free  — free-DOF pressure base flow             (length n_p_free)
  s0_full  — full-DOF solution vector (including prescribed BCs)
  converged — whether the residual fell below `tol` within `max_iter` iterations

The initial guess applies the selected inhomogeneous velocity boundary policy
with zero interior values, or uses `s_init` (a full-DOF vector) when given — used to warm-start a
continuation in Re, e.g. following the (unstable) steady branch above Re_c.
Convergence is monitored by the free-DOF residual ℓ²-norm.

With an [`AsymptoticFreestreamBC`](@ref) the far-field strengths are solved for with the
field, so the boundary values of the returned `s_full` include their far field, and the
residual its outlet traction.
"""
function solve_steady_state(fom; Re0::Float64, tol::Float64 = 1e-10, max_iter::Int = 30,
        s_init::Union{Nothing, Vector{Float64}} = nothing)
    N = ndofs(fom.dof_handler)
    far_field = fom.far_field

    # Allocate once outside the loop
    K_full = allocate_matrix(fom.dof_handler)
    R_full = zeros(N)

    # Initial guess: prescribed base-flow BCs with zero interior, or warm start
    s_full = s_init === nothing ? zeros(N) : copy(s_init)
    apply!(s_full, fom.base_flow_constraints)   # sets prescribed DOFs to Poiseuille / no-slip
    if far_field !== nothing
        velocity = fom.boundary_conditions.freestream.velocity
        c = s_init === nothing ? zeros(size(far_field.functionals, 1)) :
            _far_field_strengths(far_field, s_init, velocity)
        mul!(s_full, transpose(far_field.boundary_modes), c, 1.0, 1.0)
        load = _outlet_load(far_field, velocity)[fom.free, :]
    end

    converged = false
    for iter in 1:max_iter
        assemble_steady_nse!(K_full, R_full, s_full, fom, Re0)

        # The update vanishes at the prescribed DOFs, save the far-field boundary modes
        residual = R_full[fom.free]
        if far_field !== nothing
            mul!(residual, load, c, 1.0, 1.0)
            strengths = _far_field_strengths(far_field, s_full, velocity)
            residual = vcat(residual, c .- strengths)
        end
        res_norm = norm(residual)
        @info "  Newton iter $iter (Re₀ = $Re0): ‖R‖ = $(round(res_norm; sigdigits=4))"

        if res_norm < tol
            converged = true
            break
        end

        if far_field === nothing
            s_full[fom.free] .-= klu(K_full[fom.free, fom.free]) \ residual
        else
            jacobian = vcat(_state_columns(K_full, fom) + _strength_columns(load, fom),
                _far_field_rows(far_field))
            δx = klu(jacobian) \ residual
            mul!(s_full, far_field.embedding, δx, -1.0, 1.0)
            c .-= δx[(fom.n_free_dpim + 1):end]
        end
    end

    converged || @warn "Newton did not converge in $max_iter iterations"

    # Split the free-DOF solution into velocity and pressure
    # Determine which free DOFs belong to each field
    u0_free, p0_free = _split_free_solution(s_full, fom)

    return u0_free, p0_free, s_full, converged
end

"""
	_split_free_solution(s_full, fom) -> (u0_free, p0_free)

Extract velocity and pressure components from the full solution vector,
restricted to free DOFs.
"""
function _split_free_solution(s_full, fom)
    # Collect all global DOF indices belonging to :u (velocity) and :p (pressure)
    u_global = Set{Int}()
    p_global = Set{Int}()
    for element in CellIterator(fom.dof_handler)
        dofs = celldofs(element)
        union!(u_global, dofs[fom.dof_range_u])
        union!(p_global, dofs[fom.dof_range_p])
    end

    # Free velocity DOFs (sorted global index → local free index)
    u_free_global = sort(collect(intersect(u_global, Set(fom.free))))
    p_free_global = sort(collect(intersect(p_global, Set(fom.free))))

    u0_free = s_full[u_free_global]
    p0_free = s_full[p_free_global]

    return u0_free, p0_free
end

# ─────────────────────────────────────────────────────────────────────────────
# Drag / lift validation (Turek–Schäfer benchmark values at Re = 20)
# ─────────────────────────────────────────────────────────────────────────────

"""
	compute_drag_lift(s_full, fom; Re0) -> (Cd, Cl)

Compute drag and lift coefficients by integrating the stress tensor over the
cylinder boundary.  Reference values (Turek–Schäfer benchmark, Re = 20):
  Cd ≈ 5.57,  Cl ≈ 0.011.
"""
function compute_drag_lift(s_full, fom; Re0::Float64)
    D = fom.reference_length
    U = U_MEAN
    ref = U^2 * D   # reference force (per unit depth, ρ = 1): Cd = 2·F/(ρ·U²·D)

    Fd = 0.0
    Fl = 0.0

    # Facet integration over cylinder boundary
    velocity_interpolation = Lagrange{RefTriangle, 2}()^2
    geometry_interpolation = Lagrange{RefTriangle, 1}()
    facet_quadrature_rule = FacetQuadratureRule{RefTriangle}(4)
    velocity_facet_values = FacetValues(facet_quadrature_rule, velocity_interpolation, geometry_interpolation)

    pressure_interpolation = Lagrange{RefTriangle, 1}()
    pressure_facet_values = FacetValues(facet_quadrature_rule, pressure_interpolation, geometry_interpolation)

    cyl_set = getfacetset(fom.grid, fom.obstacle_tag)

    for (cell_idx, local_facet_idx) in cyl_set
        element = CellIterator(fom.dof_handler)
        # seek to the correct cell (Ferrite v1: use element index directly)
        # This is a simplified approach; a more efficient one uses a FacetIterator
        cell = CellCache(fom.dof_handler)
        reinit!(cell, cell_idx)
        dofs = celldofs(cell)
        u_e = s_full[dofs[fom.dof_range_u]]
        p_e = s_full[dofs[fom.dof_range_p]]

        reinit!(velocity_facet_values, cell, local_facet_idx)
        reinit!(pressure_facet_values, cell, local_facet_idx)

        for q in 1:getnquadpoints(velocity_facet_values)
            dΓ = getdetJdV(velocity_facet_values, q)
            n = getnormal(velocity_facet_values, q)               # outward normal on cylinder

            ∇u_q = function_gradient(velocity_facet_values, q, u_e)
            p_q = function_value(pressure_facet_values, q, p_e)

            # Stress tensor: σ = -p I + (1/Re₀)(∇u + ∇u^T)
            σ = -p_q * one(∇u_q) + (fom.reference_length/Re0) * (∇u_q + transpose(∇u_q))
            traction = σ ⋅ n   # Vec{2}

            Fd += traction[1] * dΓ   # x-component → drag
            Fl += traction[2] * dΓ   # y-component → lift
        end
    end

    Cd = -2.0 * Fd / ref   # negative: Turek convention (force on fluid → on cylinder)
    Cl = -2.0 * Fl / ref

    return Cd, Cl
end
