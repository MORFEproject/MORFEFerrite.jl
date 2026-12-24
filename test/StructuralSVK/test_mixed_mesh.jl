using Ferrite, LinearAlgebra, MORFE, MORFEFerrite

const _MIXED_SVK = MORFEFerrite.StructuralSVK
function _write_mixed_test_mesh(path; pyramid_type = "pyr2", tet_entity = 23, second_tet = false)
    # The pyramid's square base touches the prism; a triangular side touches the tet.
    prism = [(0,0,0), (2,0,0), (0,2,0), (0,0,2), (2,0,2), (0,2,2),
        (1,0,0), (0,1,0), (1,1,0), (0,0,1), (1,0,1), (2,0,1),
        (0,1,1), (1,1,1), (0,2,1), (1,0,2), (0,1,2), (1,1,2)]
    pyramid = [(0,0,0), (2,0,0), (0,0,2), (2,0,2), (0,-2,0),
        (1,0,0), (0,0,1), (1,0,1), (2,0,1), (1,0,2),
        (0,-1,0), (1,-1,0), (0,-1,1), (1,-1,1)]
    tet = [(0,0,0), (0,-2,0), (0,0,2), (-2,0,0),
        (0,-1,0), (0,0,1), (0,-1,1), (-1,0,0), (-1,-1,0), (-1,0,1)]
    lower_tet = [(0,0,0), (0,-2,0), (-2,0,0), (0,0,-2),
        (0,-1,0), (-1,0,0), (-1,-1,0), (0,0,-1), (0,-1,-1), (-1,0,-1)]
    top = [(0,0,2), (2,0,2), (0,2,2), (1,0,2), (0,1,2), (1,1,2)]
    nodes = unique(vcat(prism, pyramid, tet, second_tet ? lower_tet : NTuple{3, Int}[]))
    ids = Dict(x => i - 1 for (i, x) in enumerate(nodes))
    open(path, "w") do io
        println(io, "3 # sdim\n$(length(nodes)) # number of mesh vertices")
        println(io, "0 # lowest mesh vertex index\n\n# Mesh vertex coordinates")
        for node in nodes
            println(io, join(node, " "))
        end
        elements = (("prism2", prism, 17), ("tet2", tet, tet_entity),
            (pyramid_type, pyramid, 31), ("tri2", top, 0))
        second_tet && (elements = (elements..., ("tet2", lower_tet, 0)))
        for (kind, cell, entity) in elements
            println(io, "\n$(length(kind)) $kind # type name\n\n")
            println(io, "$(length(cell)) # number of vertices per element\n1 # number of elements")
            println(io, "# Elements\n", join(getindex.(Ref(ids), cell), " "))
            if entity !== nothing
                println(io, "\n1 # number of geometric entity indices\n# Geometric entity indices\n$entity")
            end
        end
    end
    return length(nodes)
end

@testset "mixed quadratic structural mesh" begin
    @test_throws ArgumentError MORFEFerrite.Common.MeshIO._comsol_cells(
        Ferrite.QuadraticTetrahedron, collect(1:11), 1:10, Val(10))

    mktempdir() do directory
        path = joinpath(directory, "mixed.mphtxt")
        n_nodes = _write_mixed_test_mesh(path)
        read_mesh = MORFEFerrite.Common.MeshIO._read_mesh
        raw = read_mesh(path)
        @test (raw[8], raw[10], raw[14]) == ([23], [17], [31])
        grid, clamped = load_comsol_grid(path, Set([1]); scale = 0.5)
        @test getncells(grid) == 3
        @test length(clamped) == 6
        @test all(i -> Ferrite.getnodes(grid)[i].x[3] == 1, clamped)
        addfacetset!(grid, "bottom", x -> x[3] == 0)
        material = _MIXED_SVK.SVKMaterial(E = 1.0, ν = 0.0, ρ = 1.0)
        damping = _MIXED_SVK.RayleighDamping(α = 0.0, β = 0.0)
        m = _MIXED_SVK.mechanical_model(grid, clamped; material, damping)
        @test m.info.n_dofs_total == 3n_nodes
        @test m.info.n_dofs == 3(n_nodes - length(clamped))
        @test m.info.quad_order == (8, 4, 6)
        @test isposdef(Symmetric(Matrix(m.M)))
        motion = zeros(m.info.n_dofs)
        for (i, node) in enumerate(Ferrite.getnodes(grid))
            i in clamped && continue
            motion[_MIXED_SVK.probe_dof(m, i, 3)] = node.x[3] - 1
        end
        sp = MORFE.spectrum(m; nev = 2)
        (; model) = MORFEFerrite.build_model(m; spectrum = sp)
        # With zero Poisson ratio and this affine motion, the quadratic and cubic
        # Piola stresses are 3/2 and 1/2 times the linear stress on every cell.
        for (degree, ratio) in ((2, 1.5), (3, 0.5))
            force = zeros(ComplexF64, length(motion))
            MORFE.evaluate_nonlinear_terms!(force, model, degree, (motion, zero(motion)))
            @test force ≈ -ratio * (m.K * motion)
        end
        pressure = _MIXED_SVK.surface_pressure_vector(m,
            _MIXED_SVK.SurfacePressure(boundary = "bottom", pressure = 1.0))
        @test sum(pressure) ≈ 1.5

        _write_mixed_test_mesh(path; tet_entity = nothing)
        raw = read_mesh(path)
        @test raw[8] == [nothing]
        @test raw[14] == [31]

        # A hex2 block with the wrong node count must still be rejected.
        _write_mixed_test_mesh(path; pyramid_type = "hex2")
        @test_throws ArgumentError load_comsol_grid(path, Set([1]))
    end

    @testset "COMSOL domain materials with the same cell type" begin
        mktempdir() do directory
            path = joinpath(directory, "domains.mphtxt")
            n_nodes = _write_mixed_test_mesh(path; second_tet = true)
            grid, clamped = load_comsol_grid(path, Set([1]); scale = 0.5)
            @test collect(getcellset(grid, "comsol_domain_0")) == [3]
            @test collect(getcellset(grid, "comsol_domain_23")) == [2]
            @test collect(getcellset(grid, "comsol_domain_31")) == [4]

            base = _MIXED_SVK.SVKMaterial(E = 1.0, ν = 0.0, ρ = 1.0)
            lower = _MIXED_SVK.SVKMaterial(E = 2.0, ν = 0.0, ρ = 3.0)
            material = Dict(0 => lower, 17 => base, 23 => base, 31 => base)
            damping = _MIXED_SVK.RayleighDamping(α = 0.0, β = 0.0)
            m = _MIXED_SVK.mechanical_model(path; dirichlet = Set([1]),
                scale = 0.5, material, damping)
            uniform = _MIXED_SVK.mechanical_model(grid, clamped; material = base, damping)
            @test m.info.n_dofs_total == uniform.info.n_dofs_total == 3n_nodes
            node = findfirst(n -> n.x[3] == -1, getnodes(grid))
            i = _MIXED_SVK.probe_dof(m, node, 3)
            j = _MIXED_SVK.probe_dof(uniform, node, 3)
            @test uniform.K[j, j] > 0
            @test m.K[i, i] ≈ 2 * uniform.K[j, j]
            @test m.M[i, i] ≈ 3 * uniform.M[j, j]

            motion = zeros(ComplexF64, m.info.n_dofs)
            for (id, n) in enumerate(getnodes(grid))
                id in clamped && continue
                motion[_MIXED_SVK.probe_dof(m, id, 3)] = n.x[3] - 1
            end
            for (degree, ratio) in ((2, 1.5), (3, 0.5))
                force = zero(motion)
                for term in m.term_factory(degree)
                    MORFE.evaluate_term!(force, term, (motion, motion), nothing)
                end
                @test force ≈ -ratio * (m.K * motion)
            end

            @test_throws ArgumentError _MIXED_SVK.mechanical_model(grid, clamped;
                material = merge(material, Dict(999 => base)), damping)
            _write_mixed_test_mesh(path; second_tet = true, tet_entity = nothing)
            missing_grid, _ = load_comsol_grid(path, Set([1]))
            @test collect(getcellset(missing_grid, "comsol_domain_0")) == [3]
            @test_throws ArgumentError _MIXED_SVK.mechanical_model(missing_grid, clamped;
                material = delete!(copy(material), 23), damping)
        end
    end

    @testset "COMSOL 27-node hexahedron" begin
        path = joinpath(@__DIR__, "..", "fixtures", "mesh", "Comsol", "single_h27.mphtxt")
        grid, _ = load_comsol_grid(path, Set{Int}())
        cell = only(Ferrite.getcells(grid))
        @test cell isa Ferrite.QuadraticHexahedron
        ip = Ferrite.geometric_interpolation(typeof(cell))
        @test Ferrite.getcoordinates(grid, 1) ≈
              [(ξ + Vec((1.0, 1.0, 1.0))) / 2 for ξ in Ferrite.reference_coordinates(ip)]
        @test MORFEFerrite.Common.MeshIO._read_mesh(path)[12] == [1]
        @test collect(getcellset(grid, "comsol_domain_1")) == [1]
    end
end
