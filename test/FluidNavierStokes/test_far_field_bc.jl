using Ferrite
using LinearAlgebra
using MORFE
using MORFEFerrite
using SparseArrays
using Test

const FFBC = MORFEFerrite.FluidNavierStokes

# A square with the freestream on the left, top and bottom, natural traction on the right,
# and a short no-slip wall there to give the flow lift and drag. The far field sits off
# the nodes, so no DOF lies on its singularity.
function _far_field_case(; Re0 = 1.0)
    grid = generate_grid(Triangle, (16, 16), Vec((-1.0, -1.0)), Vec((1.0, 1.0)))
    addfacetset!(grid, "Inlet", x -> x[1] ≈ -1)
    addfacetset!(grid, "Farfield", x -> abs(x[2]) ≈ 1)
    addfacetset!(grid, "Obstacle", x -> x[1] ≈ 1 && abs(x[2]) < 0.2)
    addfacetset!(grid, "Outlet", x -> x[1] ≈ 1 && abs(x[2]) > 0.1)
    bc = FFBC.AsymptoticFreestreamBC((cosd(10), sind(10)); centre = (0.013, 0.007),
        radii = (0.3, 0.8))
    fom = FFBC.setup_fem(grid; obstacle_tag = "Obstacle", reference_length = 0.1,
        boundary_conditions = bc)
    return (; grid, bc, fom, U = Vec{2}(bc.freestream.velocity))
end

function _residual(fom, s_full, Re0)
    R = zeros(ndofs(fom.dof_handler))
    FFBC.assemble_steady_nse!(allocate_matrix(fom.dof_handler), R, s_full, fom, Re0)
    return R
end

# The far field of strengths c = (Γ, Q, D₁, D₂) about `centre`, from its complex velocity
# u − iv = (Q − iΓ)/(2πz) + (D₁ − iD₂)/(2πz²).
function _far_field_velocity(c, centre)
    return function (x)
        z = complex(x[1] - centre[1], x[2] - centre[2])
        w = (c[2] - im * c[1]) / (2π * z) + (c[3] - im * c[4]) / (2π * z^2)
        return Vec{2}((real(w), -imag(w)))
    end
end

@testset "asymptotic freestream: far-field data" begin
    (; grid, bc, fom, U) = _far_field_case()
    far_field = fom.far_field
    plain = FFBC.setup_fem(grid; obstacle_tag = "Obstacle", reference_length = 0.1,
        boundary_conditions = bc.freestream)
    prescribed = fom.base_flow_constraints.prescribed_dofs
    @test prescribed == plain.base_flow_constraints.prescribed_dofs
    @test fom.free_dpim == plain.free_dpim
    @test fom.n_state == fom.n_free_dpim + 4
    @test plain.far_field === nothing && plain.n_state == plain.n_free_dpim
    @test fom.model_fingerprint != plain.model_fingerprint

    # The boundary modes live on the prescribed DOFs
    modes_support = unique(findnz(far_field.boundary_modes)[2])
    @test !isempty(modes_support) && modes_support ⊆ prescribed
    @test FFBC.state_embedding(fom) === far_field.embedding
    @test FFBC.state_embedding(plain) == far_field.embedding[:, 1:fom.n_free_dpim]

    # The functionals return the strengths of an interpolated far field, and zero for
    # uniform flow, to round-off
    N = ndofs(fom.dof_handler)
    for c in ([0.0, 0.0, 0.0, 0.0], [0.37, 0.0, 0.0, 0.0], [0.0, -0.21, 0.0, 0.0],
        [0.0, 0.0, 0.05, -0.08], [-0.8, 0.45, -0.02, 0.03])
        far = _far_field_velocity(c, bc.centre)
        field = apply_analytical!(zeros(N), fom.dof_handler, :u, x -> U + far(x))
        @test FFBC._far_field_strengths(far_field, field, U)≈c atol=1e-12
    end

    # The outlet load integrates the far-field pressure against the test functions: on
    # the constant field e_x, Σⱼ T_i[j, k] e_x(xⱼ) = −∫ (e_i·g_k)(e_x·n) ds, here along
    # x = 1, where n = (1, 0), for |y| from 0.125 to 1 (trapezoidal reference)
    e_x = apply_analytical!(zeros(N), fom.dof_handler, :u, x -> Vec{2}((1.0, 0.0)))
    ys = range(0.125, 1; length = 20_001)
    for k in 1:4
        g = _far_field_velocity(Float64.(1:4 .== k), bc.centre)
        for (i, T) in enumerate(far_field.outlet_load)
            f(y) = g(Vec{2}((1.0, y)))[i] + g(Vec{2}((1.0, -y)))[i]
            reference = -step(ys) * (sum(f, ys) - (f(first(ys)) + f(last(ys))) / 2)
            @test dot(T[:, k], e_x)≈reference rtol=1e-7
        end
    end
end

@testset "asymptotic freestream: exact extended operators" begin
    (; fom, U) = _far_field_case()
    Re0 = 40.0
    n, N = fom.n_free_dpim, ndofs(fom.dof_handler)
    K = fom.n_state - n
    P = FFBC.state_embedding(fom)
    load = FFBC._outlet_load(fom.far_field, U)
    s₀ = randn(N)
    B₀, B₁ = FFBC.assemble_linear_operators(s₀, fom; Re0)
    @test size(B₀) == size(B₁) == (fom.n_state, fom.n_state)

    # The residual is quadratic and the outlet load linear in the strengths, so a central
    # difference along P x, plus the load of the strengths of x, is the tangent exactly
    signs = [v ? 1.0 : -1.0 for v in FFBC.velocity_dof_mask(fom)[fom.free_dpim]]
    for _ in 1:3
        x = randn(fom.n_state)
        ε = 1e-3
        tangent = (_residual(fom, s₀ .+ ε .* (P * x), Re0) .-
                   _residual(fom, s₀ .- ε .* (P * x), Re0)) ./ (2ε) .+
                  load * x[(n + 1):end]
        far_rows = x[(n + 1):end] .- fom.far_field.functionals * (P * x)
        expected = vcat(signs .* tangent[fom.free_dpim], far_rows)
        @test norm(B₀ * x - expected) <= 1e-9 * norm(expected)
    end

    # B₁ is the velocity mass acting on P x, and the far-field rows carry no time derivative
    M = FFBC.assemble_velocity_mass_full(fom)
    x = randn(fom.n_state)
    @test B₁ * x ≈ vcat((M * (P * x))[fom.free_dpim], zeros(K))

    # The quadratic part of the residual is the convection term, on the boundary modes too
    K₀ = allocate_matrix(fom.dof_handler)
    R₀ = zeros(N)
    FFBC.assemble_steady_nse!(K₀, R₀, s₀, fom, Re0)
    δ = P * x
    quadratic = _residual(fom, s₀ .+ δ, Re0) .- R₀ .- K₀ * δ
    expected = vcat(-quadratic[fom.free_dpim], zeros(K))
    term = FFBC.FluidConvection(fom)
    direct = zeros(ComplexF64, fom.n_state)
    MORFE.evaluate_term!(direct, term, (ComplexF64.(x),), nothing)
    orbit = zeros(fom.n_state)
    FFBC.eval_perturbation_convection!(orbit, x, fom)
    @test norm(direct - expected) <= 1e-10 * norm(expected)
    @test norm(orbit - expected) <= 1e-10 * norm(expected)

    # The viscous blocks act on the state the same way
    K_visc, K_visc_rect = FFBC.assemble_K_visc(fom)
    @test size(K_visc) == (fom.n_state, fom.n_state)
    @test size(K_visc_rect) == (fom.n_state, N)
    @test K_visc * x ≈ K_visc_rect * (P * x)
end

@testset "asymptotic freestream: steady state" begin
    (; fom, U) = _far_field_case()
    Re0 = 1.0
    _, _, s_full, converged = FFBC.solve_steady_state(fom; Re0)
    @test converged
    strengths = FFBC._far_field_strengths(fom.far_field, s_full, U)
    @test all(>(1e-4), abs.(strengths[1:2]))
    # The residual with the outlet traction of its own strengths vanishes
    load = FFBC._outlet_load(fom.far_field, U)
    @test norm((_residual(fom, s_full, Re0) .+ load * strengths)[fom.free]) < 1e-9
    # Its boundary values are the freestream plus the far field of its own strengths
    uniform = zeros(ndofs(fom.dof_handler))
    apply!(uniform, fom.base_flow_constraints)
    prescribed = fom.base_flow_constraints.prescribed_dofs
    boundary = uniform .+ transpose(fom.far_field.boundary_modes) * strengths
    @test s_full[prescribed] ≈ boundary[prescribed]
    # A warm start from the solution converges at once
    _, _, again = FFBC.solve_steady_state(fom; Re0, s_init = s_full)
    @test again ≈ s_full
end
