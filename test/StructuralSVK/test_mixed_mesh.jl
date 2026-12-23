using Ferrite, LinearAlgebra, MORFE, MORFEFerrite

const _MIXED_SVK = MORFEFerrite.StructuralSVK
function _write_mixed_test_mesh(path; pyramid_type = "pyr2", tet_entity = 23)
    # The pyramid's square base touches the prism; a triangular side touches the tet.
    prism = [(0,0,0), (2,0,0), (0,2,0), (0,0,2), (2,0,2), (0,2,2),
        (1,0,0), (0,1,0), (1,1,0), (0,0,1), (1,0,1), (2,0,1),
        (0,1,1), (1,1,1), (0,2,1), (1,0,2), (0,1,2), (1,1,2)]
    pyramid = [(0,0,0), (2,0,0), (0,0,2), (2,0,2), (0,-2,0),
        (1,0,0), (0,0,1), (1,0,1), (2,0,1), (1,0,2),
        (0,-1,0), (1,-1,0), (0,-1,1), (1,-1,1)]
    tet = [(0,0,0), (0,-2,0), (0,0,2), (-2,0,0),
        (0,-1,0), (0,0,1), (0,-1,1), (-1,0,0), (-1,-1,0), (-1,0,1)]
    top = [(0,0,2), (2,0,2), (0,2,2), (1,0,2), (0,1,2), (1,1,2)]
    nodes = unique(vcat(prism, pyramid, tet))
    ids = Dict(x => i - 1 for (i, x) in enumerate(nodes))
    open(path, "w") do io
        println(io, "3 # sdim\n$(length(nodes)) # number of mesh vertices")
        println(io, "0 # lowest mesh vertex index\n\n# Mesh vertex coordinates")
        for node in nodes
            println(io, join(node, " "))
        end
        for (kind, cell, entity) in (("prism2", prism, 17), ("tet2", tet, tet_entity),
                (pyramid_type, pyramid, 31), ("tri2", top, 0))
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
        @test isempty(raw[8])
        @test raw[14] == [31]

        # A hex2 block with the wrong node count must still be rejected.
        _write_mixed_test_mesh(path; pyramid_type = "hex2")
        @test_throws ArgumentError load_comsol_grid(path, Set([1]))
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
    end
end
