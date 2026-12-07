# =====================================================================
# Far-field boundary conditions for compact external-flow domains.
#
# A uniform freestream imposed close to a body confines the flow: it ignores the
# velocity the body itself induces there. Outside its wake, far from a body with lift
# and drag, that velocity is the potential field
#
#     u_far = Γ g_Γ + Q g_Q + D₁ g_D₁ + D₂ g_D₂,
#
# with g_Γ = θ̂/(2πr) a vortex (lift ρUΓ), g_Q = r̂/(2πr) a source (drag ρUQ), and g_D₁,
# g_D₂ a dipole, of complex velocity 1/(2πz²) and −i/(2πz²). The condition imposes
# U + u_far on the upstream arc, and on the outlet the traction −p_far n of its
# pressure p_far = −U·u_far, so that neither half of the boundary truncates the field at
# order 1/r. The strengths c = (Γ, Q, D₁, D₂) are fitted to the computed velocity on an
# upstream sector of an annulus, where the flow is potential and no wake passes. They
# are extra unknowns with the extra equations
#
#     c = W s_full − M U,
#
# linear in the field and in U and free of the viscosity. The state of the reduction
# becomes x = (s, c), with s the free DoFs as before, and s_full = s_D + P x, where
# P = [E L] adds the boundary modes L c to the prescribed velocity DoFs of the
# freestream arc; the outlet traction adds T(U) c to the residual, with T linear in U.
# The model therefore stays exactly polynomial in the state, U and ν.
# =====================================================================

"""
    AsymptoticFreestreamBC(velocity; centre, radii, sector = (105.0, 285.0),
                           inlet_tag = "Inlet", farfield_tag = "Farfield",
                           outlet_tag = "Outlet")

The freestream `velocity` plus the far field of a vortex, a source and a dipole centred
at `centre`: as velocity on the `inlet_tag` and `farfield_tag` boundaries, and as the
traction of its pressure on `outlet_tag`. Any other boundary but the obstacle keeps
natural traction.

The strengths are the least-squares fit of the far field to the computed velocity over
the part of the annulus `radii[1] < r < radii[2]` whose polar angle, in degrees from 0
to 360, lies in `sector`. Keep that region clear of the body, the boundary and the wake.
The traction leaves out the quadratic and viscous parts of the far-field stress, smaller
by the factors |u_far|/|U| and ν/(|U| r).
"""
struct AsymptoticFreestreamBC <: AbstractFlowBoundaryConditions
    freestream::UniformFreestreamBC
    outlet_tag::String
    centre::NTuple{2, Float64}
    radii::NTuple{2, Float64}
    sector::NTuple{2, Float64}
    function AsymptoticFreestreamBC(freestream::UniformFreestreamBC, outlet_tag, centre,
            radii, sector)
        0 < radii[1] < radii[2] || throw(ArgumentError("radii must satisfy 0 < r₁ < r₂"))
        0 <= sector[1] < sector[2] <= 360 ||
            throw(ArgumentError("sector must satisfy 0 ≤ θ₁ < θ₂ ≤ 360"))
        new(freestream, String(outlet_tag), Float64.(Tuple(centre)),
            Float64.(Tuple(radii)), Float64.(Tuple(sector)))
    end
end
function AsymptoticFreestreamBC(velocity; centre, radii, sector = (105.0, 285.0),
        inlet_tag::AbstractString = "Inlet", farfield_tag::AbstractString = "Farfield",
        outlet_tag::AbstractString = "Outlet")
    AsymptoticFreestreamBC(UniformFreestreamBC(velocity, inlet_tag, farfield_tag),
        outlet_tag, centre, radii, sector)
end

# The prescribed DoFs and their uniform part are those of the plain freestream.
function _add_full_velocity_constraints!(constraints, grid, bc::AsymptoticFreestreamBC,
        obstacle)
    _add_full_velocity_constraints!(constraints, grid, bc.freestream, obstacle)
end
function _add_homogeneous_velocity_constraints!(constraints, grid,
        bc::AsymptoticFreestreamBC, obstacle)
    _add_homogeneous_velocity_constraints!(constraints, grid, bc.freestream, obstacle)
end
function _bc_signature(bc::AsymptoticFreestreamBC)
    join(("AsymptoticFreestreamBC", _bc_signature(bc.freestream), bc.outlet_tag,
            repr.((bc.centre..., bc.radii..., bc.sector...))...), '|')
end

"""
The far-field data of a `setup_fem` discretisation, for `K` far-field modes over `N`
DoFs and `n` free DoFs:

- `boundary_modes`, `K × N`: row k holds g_k at the prescribed DoFs of the freestream arc;
- `functionals`, `K × N`, and `uniform_response`, `K × 2`: c = functionals s_full −
  uniform_response U;
- `embedding`, `N × (n + K)`: P = [E L], so that s_full = s_D + P x;
- `outlet_load`, two `N × K` matrices (T_x, T_y): the outlet traction adds T(U) c to the
  residual, with T(U) = U_x T_x + U_y T_y.
"""
struct FarField
    boundary_modes::SparseMatrixCSC{Float64, Int}
    functionals::SparseMatrixCSC{Float64, Int}
    uniform_response::Matrix{Float64}
    embedding::SparseMatrixCSC{Float64, Int}
    outlet_load::NTuple{2, SparseMatrixCSC{Float64, Int}}
end

_far_field(::AbstractFlowBoundaryConditions, args...) = nothing

function _far_field(bc::AsymptoticFreestreamBC, grid, dof_handler, cell_values,
        facet_values, free)
    N = ndofs(dof_handler)
    modes = _far_field_modes(Vec{2}(bc.centre))
    interpolant(f) = apply_analytical!(zeros(N), dof_handler, :u, f)

    boundary_modes = sparse(permutedims(reduce(hcat,
        [_freestream_arc_values(bc.freestream, grid, dof_handler, g) for g in modes])))
    # The least-squares fit over the sector, scaled so that it returns the strengths
    # exactly on the discrete far fields; uniform flow is then removed through
    # `uniform_response`.
    raw = _sector_weights(bc, modes, dof_handler, cell_values)
    functionals = sparse(inv(raw * reduce(hcat, interpolant.(modes)))) * raw
    uniform_response = functionals * hcat(interpolant(x -> Vec{2}((1.0, 0.0))),
        interpolant(x -> Vec{2}((0.0, 1.0))))
    outlet_load = _outlet_tractions(modes, getfacetset(grid, bc.outlet_tag), dof_handler,
        facet_values)
    selection = sparse(free, 1:length(free), ones(length(free)), N, length(free))
    embedding = hcat(selection, permutedims(boundary_modes))
    return FarField(boundary_modes, functionals, uniform_response, embedding, outlet_load)
end

"The vortex, source and dipole velocity fields about `centre`, in that order."
function _far_field_modes(centre)
    vortex(x) = (d = x - centre; Vec{2}((-d[2], d[1])) / (2π * (d ⋅ d)))
    source(x) = (d = x - centre; d / (2π * (d ⋅ d)))
    dipole(x) = (d = x - centre; Vec{2}((d[1]^2 - d[2]^2, 2 * d[1] * d[2])) /
                                 (2π * (d ⋅ d)^2))
    turned_dipole(x) = (g = dipole(x); Vec{2}((-g[2], g[1])))
    return (vortex, source, dipole, turned_dipole)
end

"""The values of `g(x)` at the prescribed velocity DoFs of the freestream arc, else zero."""
function _freestream_arc_values(freestream, grid, dof_handler, g)
    constraints = ConstraintHandler(dof_handler)
    for tag in (freestream.inlet_tag, freestream.farfield_tag)
        add!(constraints, Dirichlet(:u, getfacetset(grid, tag), (x, _) -> g(x)))
    end
    close!(constraints)
    update!(constraints, 0.0)
    values = zeros(ndofs(dof_handler))
    apply!(values, constraints)
    return values
end

"""
Row k: ∫ φᵢ·g_k ρ(r) dA over the sector of the annulus, with
ρ(r) = sin²(π (r − r₁)/(r₂ − r₁)), so that the fit weighs the radii smoothly.
"""
function _sector_weights(bc, modes, dof_handler, cell_values)
    (r₁, r₂), (θ₁, θ₂) = bc.radii, bc.sector
    centre = Vec{2}(bc.centre)
    velocity_range = dof_range(dof_handler, :u)
    rows, columns, values = Int[], Int[], Float64[]
    for cell in CellIterator(dof_handler)
        reinit!(cell_values, cell)
        coordinates = getcoordinates(cell)
        dofs = celldofs(cell)
        for q in 1:getnquadpoints(cell_values)
            x = spatial_coordinate(cell_values, q, coordinates)
            d = x - centre
            r = norm(d)
            r₁ < r < r₂ && θ₁ <= mod(atand(d[2], d[1]), 360) <= θ₂ || continue
            weight = sin(π * (r - r₁) / (r₂ - r₁))^2 * getdetJdV(cell_values, q)
            for (k, g) in enumerate(modes), (i, local_dof) in enumerate(velocity_range)
                push!(rows, k); push!(columns, dofs[local_dof])
                push!(values, weight * (shape_value(cell_values, q, i) ⋅ g(x)))
            end
        end
    end
    return sparse(rows, columns, values, length(modes), ndofs(dof_handler))
end

"""
The outlet terms (T_x, T_y) of the traction −p n of p = −U·Σ c_k g_k: in the residual
the traction adds −∫ (−p n)·φⱼ ds = (U_x T_x + U_y T_y) c, with
T_i[j, k] = −∫ (e_i·g_k)(φⱼ·n) ds over `facets`.
"""
function _outlet_tractions(modes, facets, dof_handler, facet_values)
    velocity_range = dof_range(dof_handler, :u)
    rows, columns, values_x, values_y = Int[], Int[], Float64[], Float64[]
    for facet in FacetIterator(dof_handler, facets)
        reinit!(facet_values, facet)
        coordinates = getcoordinates(facet)
        dofs = celldofs(facet)
        for q in 1:getnquadpoints(facet_values)
            x = spatial_coordinate(facet_values, q, coordinates)
            n = getnormal(facet_values, q)
            dΓ = getdetJdV(facet_values, q)
            for (k, g) in enumerate(modes), (i, local_dof) in enumerate(velocity_range)
                flux = (shape_value(facet_values, q, i) ⋅ n) * dΓ
                gₓ = g(x)
                push!(rows, dofs[local_dof]); push!(columns, k)
                push!(values_x, -gₓ[1] * flux); push!(values_y, -gₓ[2] * flux)
            end
        end
    end
    N, K = ndofs(dof_handler), length(modes)
    return (sparse(rows, columns, values_x, N, K), sparse(rows, columns, values_y, N, K))
end

"""
    state_embedding(fom) -> SparseMatrixCSC

The matrix P with s_full = s_D + P x for the state `x` of the reduction: the selection of
the free DoFs, followed, with an [`AsymptoticFreestreamBC`](@ref), by the far-field
boundary modes.
"""
function state_embedding(fom)
    fom.far_field === nothing || return fom.far_field.embedding
    n = fom.n_free_dpim
    return sparse(fom.free_dpim, 1:n, ones(n), ndofs(fom.dof_handler), n)
end

# ── Operators on the state ───────────────────────────────────────────────────

"""The full-space operator `A` on the state, in the free rows: A[free, :] P."""
function _state_columns(A, fom)
    fom.far_field === nothing && return A[fom.free_dpim, fom.free_dpim]
    return A[fom.free_dpim, :] * fom.far_field.embedding
end

"""`A`, which acts on the strengths, as columns on the state: [0 A]."""
_strength_columns(A, fom) = hcat(spzeros(size(A, 1), fom.n_free_dpim), A)

"""`A` over the free rows, with zero far-field rows appended."""
function _pad_rows(A, fom)
    fom.far_field === nothing && return A
    return vcat(A, spzeros(size(fom.far_field.functionals, 1), size(A, 2)))
end

"""The far-field rows of the Jacobian: ∂(c − W s_full)/∂x = [0 I] − W P."""
function _far_field_rows(far_field)
    K, n_state = size(far_field.functionals, 1), size(far_field.embedding, 2)
    selection = sparse(1:K, (n_state - K + 1):n_state, ones(K), K, n_state)
    return selection - far_field.functionals * far_field.embedding
end

"""The far-field strengths W s_full − M U read from the full state `s_full`."""
function _far_field_strengths(far_field, s_full, velocity)
    return far_field.functionals * s_full .- far_field.uniform_response * collect(velocity)
end

"""The outlet load T(U) = U_x T_x + U_y T_y of the freestream `velocity`, `N × K`."""
function _outlet_load(far_field, velocity)
    T_x, T_y = far_field.outlet_load
    return velocity[1] .* T_x .+ velocity[2] .* T_y
end
