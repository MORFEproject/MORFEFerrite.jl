# COMSOL .mphtxt → Ferrite grid utilities.
# Export the mesh with second-order (quadratic) volume and boundary elements.
# Included by MORFEFerrite.Common.MeshIO, which loads Ferrite.

export load_comsol_grid

# -----------------------------------------------------------------------
# .mphtxt reader
# -----------------------------------------------------------------------

const _TR6n = 6  # Second-order triangle (6 nodes)
const _QU9n = 9  # Second-order quadrilateral (9 nodes)
const _P18n = 18  # Second-order prism (18 nodes)
const _T10n = 10  # Second-order tetrahedron (10 nodes)
const _PY14n = 14  # Second-order pyramid (14 nodes)
const _H27n = 27  # Second-order hexahedron (27 nodes)

function _element_data_line(io)
    while !eof(io)
        line = strip(readline(io))
        occursin("# type name", line) && break
        isempty(line) || startswith(line, '#') || return split(line)
    end
    throw(ArgumentError("incomplete COMSOL volume element block"))
end

function _read_volume_elements!(connectivity, entity_ids, io, kind, expected_width, nn)
    width = parse(Int, first(_element_data_line(io)))
    width == expected_width ||
        throw(ArgumentError("unsupported COMSOL $kind element with $width nodes"))
    count = parse(Int, first(_element_data_line(io)))
    for _ in 1:count
        parts = _element_data_line(io)
        length(parts) == width ||
            throw(ArgumentError("expected $width nodes in COMSOL $kind element"))
        for part in parts
            node = parse(Int, part) + 1
            1 <= node <= nn ||
                throw(ArgumentError("COMSOL $kind element references missing node $(node - 1)"))
            push!(connectivity, node)
        end
    end
    while !eof(io)
        offset = position(io)
        line = readline(io)
        if contains(line, "# number of geometric entity indices")
            nids = parse(Int, first(split(line)))
            nids == 0 && break
            nids == count ||
                throw(ArgumentError("expected $count COMSOL $kind entity IDs, found $nids"))
        elseif contains(line, "# Geometric entity indices")
            for _ in 1:count
                push!(entity_ids, parse(Int, strip(readline(io))))
            end
            return nothing
        elseif contains(line, "# type name")
            seek(io, offset)
            break
        end
    end
    append!(entity_ids, (nothing for _ in 1:count))
    return nothing
end

function _read_mesh(mesh_file::AbstractString)
    neT6 = 0
    e2nT6 = Int64[]
    e2gT6 = Int64[]
    neQ9 = 0
    e2nQ9 = Int64[]
    e2gQ9 = Int64[]
    e2nP18 = Int64[]
    e2gP18 = Union{Nothing, Int}[]
    e2nT10 = Int64[]
    e2gT10 = Union{Nothing, Int}[]
    e2nH27 = Int64[]
    e2gH27 = Union{Nothing, Int}[]
    e2nPY14 = Int64[]
    e2gPY14 = Union{Nothing, Int}[]
    nn = 0
    n2c = Float64[]
    open(mesh_file, "r") do fhand
        while !eof(fhand)
            line = readline(fhand)
            if contains(line, "# number of mesh vertices") ||
               contains(line, "# number of mesh points")
                nn = Meta.parse(split(line)[1])
                n2c = Vector{Float64}(undef, nn * 3)
            elseif contains(line, "# Mesh vertex coordinates") ||
                   contains(line, "# Mesh point coordinates")
                for i in 1:nn
                    parts = split(readline(fhand))
                    for j in 1:3
                        n2c[j + (i - 1) * 3] = Meta.parse(parts[j])
                    end
                end
            elseif contains(line, "tri2 # type name")
                readline(fhand)
                readline(fhand)
                readline(fhand)
                neT6 = Meta.parse(split(readline(fhand))[1])
                readline(fhand)
                e2nT6 = Vector{Int64}(undef, neT6 * _TR6n)
                e2gT6 = Vector{Int64}(undef, neT6)
                for i in 1:neT6
                    parts = split(readline(fhand))
                    for j in 1:_TR6n
                        e2nT6[j + (i - 1) * _TR6n] = Meta.parse(parts[j]) + 1
                    end
                end
                while true
                    l = readline(fhand)
                    if contains(l, "# Geometric entity indices")
                        for i in 1:neT6
                            e2gT6[i] = Meta.parse(readline(fhand)) + 1
                        end
                        break
                    end
                end
            elseif contains(line, "quad2 # type name")
                readline(fhand)
                readline(fhand)
                readline(fhand)
                neQ9 = Meta.parse(split(readline(fhand))[1])
                readline(fhand)
                e2nQ9 = Vector{Int64}(undef, neQ9 * _QU9n)
                e2gQ9 = Vector{Int64}(undef, neQ9)
                for i in 1:neQ9
                    parts = split(readline(fhand))
                    for j in 1:_QU9n
                        e2nQ9[j + (i - 1) * _QU9n] = Meta.parse(parts[j]) + 1
                    end
                end
                while true
                    l = readline(fhand)
                    if contains(l, "# Geometric entity indices")
                        for i in 1:neQ9
                            e2gQ9[i] = Meta.parse(readline(fhand)) + 1
                        end
                        break
                    end
                end
            elseif contains(line, "prism2 # type name")
                _read_volume_elements!(e2nP18, e2gP18, fhand, "prism2", _P18n, nn)
            elseif contains(line, "tet2 # type name")
                _read_volume_elements!(e2nT10, e2gT10, fhand, "tet2", _T10n, nn)
            elseif contains(line, "pyr2 # type name")
                _read_volume_elements!(e2nPY14, e2gPY14, fhand, "pyr2", _PY14n, nn)
            elseif contains(line, "hex2 # type name")
                _read_volume_elements!(e2nH27, e2gH27, fhand, "hex2", _H27n, nn)
            elseif contains(line, "# type name")
                kind = last(split(first(split(line, '#'; limit = 2))))
                kind in ("vtx", "edg", "edg2") && continue
                throw(ArgumentError("unsupported COMSOL element type: $kind"))
            end
        end
    end
    return nn, n2c, e2nT6, e2gT6, e2nQ9, e2gQ9, e2nT10, e2gT10,
           e2nP18, e2gP18, e2nH27, e2gH27, e2nPY14, e2gPY14
end

# -----------------------------------------------------------------------
# QuadraticWedge cell type (18-node P18 prism, Ferrite RefPrism)
# -----------------------------------------------------------------------

struct QuadraticWedge <: Ferrite.AbstractCell{Ferrite.RefPrism}
    nodes::NTuple{_P18n, Int}
end
function Ferrite.default_interpolation(::Type{QuadraticWedge})
    Ferrite.Lagrange{Ferrite.RefPrism, 2}()
end
function Ferrite.geometric_interpolation(::Type{QuadraticWedge})
    Ferrite.Lagrange{Ferrite.RefPrism, 2}()
end

struct QuadraticPyramid <: Ferrite.AbstractCell{Ferrite.RefPyramid}
    nodes::NTuple{_PY14n, Int}
end
function Ferrite.geometric_interpolation(::Type{QuadraticPyramid})
    Ferrite.Lagrange{Ferrite.RefPyramid, 2}()
end

# COMSOL prism2 → Ferrite RefPrism node permutation (matches ComsolToGmsh perm_P18)
const PERM_P18 = [1, 2, 3, 4, 5, 6, 7, 8, 10, 9, 12, 15, 16, 17, 18, 11, 13, 14]
const PERM_T10 = [1, 2, 3, 4, 5, 7, 6, 8, 9, 10]
const PERM_PY14 = [1, 2, 3, 4, 5, 6, 7, 11, 9, 12, 10, 13, 14, 8]
const PERM_H27 = [1, 2, 4, 3, 5, 6, 8, 7, 9, 10, 13, 12, 22, 25, 16, 27,
                  21, 11, 23, 14, 26, 15, 20, 24, 17, 18, 19]

function _comsol_cells(::Type{C}, connectivity, permutation, ::Val{N}) where {C, N}
    length(connectivity) % N == 0 ||
        throw(ArgumentError("expected connectivity length to be a multiple of $N, got $(length(connectivity))"))
    n_elements = length(connectivity) ÷ N
    return [C(ntuple(j -> connectivity[(i - 1) * N + permutation[j]], Val(N)))
            for i in 1:n_elements]
end

_comsol_domain_cellset(id::Integer) = "comsol_domain_$id"

# -----------------------------------------------------------------------
# Public API
# -----------------------------------------------------------------------

"""
    load_comsol_grid(path, dirichlet_entity_ids; scale = 1.0) -> (grid, constrained_nodes)

Read a COMSOL `.mphtxt` file with 18-node prisms (`prism2`), 10-node tetrahedra
(`tet2`), 14-node pyramids (`pyr2`), or 27-node hexahedra (`hex2`), including mixtures. Return the Ferrite
`Grid` and the `Set{Int}` of node indices lying on the Dirichlet boundaries.
Other volume element types are rejected. `dirichlet_entity_ids` is the set of
COMSOL geometric entity IDs (1-indexed, i.e. raw file ID + 1) whose surface
elements define the clamped region. Cells with a volume entity ID are added to
`comsol_domain_<id>` cell sets, using the raw file IDs (no `+1`).

`scale` multiplies every node coordinate on load — use it when the mesh and the
material constants are in different unit systems (e.g. `scale = 1e-3` for a mesh
drawn in millimetres against SI material data). Scaling the geometry here rather
than afterwards keeps the DOF numbering and the entity sets untouched.
"""
function load_comsol_grid(mphtxt_path::AbstractString, dirichlet_entity_ids::Set{Int};
        scale::Real = 1.0)
    nn, n2c, e2nT6, e2gT6, e2nQ9, e2gQ9, e2nT10, e2gT10,
        e2nP18, e2gP18, e2nH27, e2gH27, e2nPY14, e2gPY14 =
        _read_mesh(mphtxt_path)

    σ = Float64(scale)
    nodes = [Ferrite.Node(Ferrite.Vec{3, Float64}((
                 σ * n2c[3i - 2], σ * n2c[3i - 1], σ * n2c[3i])))
             for i in 1:nn]

    groups = filter(!isempty, (
        _comsol_cells(QuadraticWedge, e2nP18, PERM_P18, Val(_P18n)),
        _comsol_cells(Ferrite.QuadraticTetrahedron, e2nT10, PERM_T10, Val(_T10n)),
        _comsol_cells(QuadraticPyramid, e2nPY14, PERM_PY14, Val(_PY14n)),
        _comsol_cells(Ferrite.QuadraticHexahedron, e2nH27, PERM_H27, Val(_H27n))))
    isempty(groups) && throw(ArgumentError("no supported COMSOL volume elements in $mphtxt_path"))
    cells = length(groups) == 1 ? only(groups) : vcat(Ferrite.AbstractCell[], groups...)
    grid = Ferrite.Grid(cells, nodes)

    domains = Dict{Int, Vector{Int}}()
    for (cell, id) in enumerate(Iterators.flatten((e2gP18, e2gT10, e2gPY14, e2gH27)))
        id === nothing && continue
        push!(get!(Vector{Int}, domains, id), cell)
    end
    for (id, domain_cells) in domains
        Ferrite.addcellset!(grid, _comsol_domain_cellset(id), domain_cells)
    end

    constrained = Set{Int}()
    for i in 1:(length(e2nT6) ÷ 6)
        e2gT6[i] ∈ dirichlet_entity_ids || continue
        for j in 1:6
            push!(constrained, e2nT6[(i - 1) * 6 + j])
        end
    end
    for i in 1:(length(e2nQ9) ÷ 9)
        e2gQ9[i] ∈ dirichlet_entity_ids || continue
        for j in 1:9
            push!(constrained, e2nQ9[(i - 1) * 9 + j])
        end
    end

    return grid, constrained
end
