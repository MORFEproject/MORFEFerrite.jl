# Ferrite cells are parametrised by their reference shape: `AbstractCell{refshape}`.
_refshape(::Ferrite.AbstractCell{RS}) where {RS} = RS

const _StructuralMaterial = Union{SVKMaterial, AnisotropicMaterial}

"""
    default_quad_order(RefShape, fe_order) -> Int
    default_quad_order(grid::Ferrite.Grid, fe_order) -> Int

The quadrature order [`mechanical_model`](@ref) uses when none is given: the lowest that
integrates the element mass matrix of `Lagrange{RefShape, fe_order}` exactly. The grid
method takes the reference shape of the grid's first cell.

Ferrite reads `QuadratureRule{RefShape}(n)` as Gauss points per direction on hexahedra
but as a total polynomial degree on tetrahedra, prisms and pyramids, so the default
differs by shape:

| Reference shape  | Mass integrand ``N_i N_j``                      | Default  |
|:---------------- |:----------------------------------------------- |:-------- |
| `RefHexahedron`  | degree `2p` in each direction                   | `p + 1`  |
| `RefTetrahedron` | total degree `2p`                               | `2p`     |
| `RefPrism`       | total degree `4p` (triangle ⊗ line, each `2p`) | `4p`     |
| `RefPyramid`     | rational, never exact                           | `2p + 2` |

Pyramid shape functions are rational, so no rule integrates them exactly; `2p + 2` gives
a full-rank element mass matrix for `p ≤ 2`, and for `p = 2` it is Ferrite's highest
pyramid rule. Below the default an element can have fewer quadrature points than shape
functions; [`mechanical_model`](@ref) warns when the element mass matrix is then singular
or indefinite.
"""
default_quad_order(::Type{<:Ferrite.RefHypercube}, fe_order::Integer) = fe_order + 1
default_quad_order(::Type{<:Ferrite.RefSimplex}, fe_order::Integer) = 2fe_order
default_quad_order(::Type{RefPrism}, fe_order::Integer) = 4fe_order
default_quad_order(::Type{RefPyramid}, fe_order::Integer) = 2fe_order + 2
function default_quad_order(grid::Ferrite.Grid, fe_order::Integer)
    default_quad_order(_refshape(Ferrite.getcells(grid, 1)), fe_order)
end

"""
    _check_mass_quadrature(RefShape, fe_order, quadrature_rule, quad_order)

Warn when `quadrature_rule` makes the element mass matrix of `Lagrange{RefShape,
fe_order}` singular or indefinite on the reference element.

With positive weights the rank found here is that of every cell with a positive Jacobian:
the cell matrix is `Σ_q w_q det J_q N(ξ_q) N(ξ_q)ᵀ`, whose rank does not depend on the
positive factors `w_q det J_q`. A singular element matrix does not always make the
assembled `M` singular, because neighbours can cover its null space, but a cell with
enough unshared nodes (a corner of the mesh) leaves a null vector of `M`, and possibly of
`K` too, and then `s²M + sC + K` is singular for every `s`.
"""
function _check_mass_quadrature(::Type{RefShape}, fe_order::Int, quadrature_rule,
        quad_order::Int) where {RefShape}
    interpolation = Lagrange{RefShape, fe_order}()
    n = getnbasefunctions(interpolation)
    mass = zeros(n, n)
    values = zeros(n)
    for (ξ, w) in zip(Ferrite.getpoints(quadrature_rule), Ferrite.getweights(quadrature_rule))
        for i in 1:n
            values[i] = Ferrite.reference_shape_value(interpolation, ξ, i)
        end
        mass .+= w .* (values * values')
    end
    λ = eigvals(Symmetric(mass))
    tol = 1e-10 * λ[end]
    λ[1] > tol && return nothing
    defect = λ[1] < -tol ? "indefinite" : "singular"
    @warn """
          quad_order = $quad_order is too low for Lagrange{$RefShape, $fe_order}: the \
          element mass matrix is $defect (only $(count(>(tol), λ)) of its $n eigenvalues \
          are positive, with $(getnquadpoints(quadrature_rule)) quadrature points). The \
          assembled M can then be $defect too, which makes the cohomological equations \
          ill-posed. The default for this element is quad_order = \
          $(default_quad_order(RefShape, fe_order)); see `default_quad_order`.
          """
    return nothing
end

"""
    mechanical_model(grid::Ferrite.Grid, constrained_nodes::Set{Int};
                     material, damping, fe_order = 2,
                     quad_order = nothing)
    mechanical_model(grid::Ferrite.Grid; material, damping, dirichlet, fe_order = 2,
                     quad_order = nothing)
    mechanical_model(mesh_path::AbstractString; material, damping, dirichlet,
                     scale = 1.0, fe_order = 2,
                     quad_order = nothing)

Assemble a three-dimensional `AssembledMechanicalModel` from a Ferrite grid or
mesh file. The displacement interpolation is `Lagrange{RefShape,fe_order}()^3`;
the returned `K`, `M`, and `C = αM + βK` are restricted to free DOFs, while the
model retains the Ferrite objects needed to construct its quadratic and cubic
SVK terms lazily.

When `quad_order` is omitted, [`default_quad_order`](@ref) is applied per cell type:
`fe_order + 1` Gauss points per direction on hexahedra, `2fe_order` on tetrahedra, `4fe_order` on prisms, and
`2fe_order + 2` on pyramids. An explicit order applies to every cell type; a warning
is emitted if it leaves the element mass matrix singular or indefinite.

`material` is an [`SVKMaterial`](@ref) or [`AnisotropicMaterial`](@ref), or a
dictionary mapping raw COMSOL volume IDs to those materials. The dictionary
must cover every cell through the imported `comsol_domain_<id>` cell sets; unknown
IDs are rejected. These IDs are not shifted, unlike the boundary IDs in `dirichlet`.

`damping` is a [`RayleighDamping`](@ref). All three displacement components are
fixed on the selected nodes or facets:

- The `constrained_nodes` overload accepts an already computed set of node indices.
- For a Ferrite grid or Gmsh `.msh` path, `dirichlet` is the name of a facet set.
- For a COMSOL `.mphtxt` path, `dirichlet` is a `Set{Int}` of 1-based boundary
  entity IDs (the raw COMSOL IDs plus one). `scale` rescales COMSOL node
  coordinates before assembly; it is ignored for Gmsh input. Direct COMSOL import
  supports 18-node prisms (`prism2`), 10-node tetrahedra (`tet2`), and 14-node
  pyramids (`pyr2`), and 27-node hexahedra (`hex2`), alone or mixed.

The returned model's `info` carries the discretisation, for post-processing and for
building terms by hand with [`svk_nonlinearity`](@ref):

- `dof_handler`: the Ferrite `DofHandler` of the displacement field `:u`, over all DOFs.
- `cell_values`: the Ferrite `CellValues` of the displacement interpolation and the
  quadrature rule of order `quad_order`. For mixed grids with multiple cell groups, `cell_values` and
  `quad_order` are tuples in the order of `cell_groups`, which holds each group's
  Ferrite `SubDofHandler`, material and interpolations.
- `dof_to_free`: `Dict{Int, Int}` from a global DOF number to its index in the free state
  vector, which is the row index of `K`, `M` and of the parametrisation `W`; constrained
  DOFs are absent.
- `n_dofs`, `n_dofs_total`: the number of free DOFs and of all DOFs.
"""
function mechanical_model(grid::Ferrite.Grid, constrained_nodes::Set{Int};
        material::Union{_StructuralMaterial, AbstractDict},
        damping::RayleighDamping,
        fe_order::Int = 2,
        quad_order::Union{Nothing, Int} = nothing)
    _mechanical_model(grid, constrained_nodes,
        "$(length(constrained_nodes)) constrained nodes";
        material, damping, fe_order, quad_order)
end

function mechanical_model(grid::Ferrite.Grid;
        material::Union{_StructuralMaterial, AbstractDict},
        damping::RayleighDamping,
        dirichlet::String,
        fe_order::Int = 2,
        quad_order::Union{Nothing, Int} = nothing)
    _mechanical_model(grid, getfacetset(grid, dirichlet), dirichlet;
        material, damping, fe_order, quad_order)
end

function mechanical_model(mesh_path::AbstractString; dirichlet, scale::Real = 1.0, kwargs...)
    if endswith(mesh_path, ".mphtxt")
        # `scale` converts the mesh units to the material's (e.g. 1e-3 for a mm
        # mesh against SI constants); ignored for Gmsh meshes.
        grid, constrained = load_comsol_grid(mesh_path, dirichlet; scale = scale)
        return mechanical_model(grid, constrained; kwargs...)
    else
        return mechanical_model(FerriteGmsh.togrid(mesh_path); dirichlet = dirichlet, kwargs...)
    end
end

function _material_groups(grid, cells, material::_StructuralMaterial)
    return map(Tuple(unique(typeof, cells))) do cell
        (; ids = findall(c -> typeof(c) === typeof(cell), cells), material)
    end
end

function _material_groups(grid, cells, materials::AbstractDict)
    domains = fill!(Vector{Union{Nothing, Int}}(undef, length(cells)), nothing)
    cellsets = Ferrite.getcellsets(grid)
    for (id, material) in materials
        id isa Integer || throw(ArgumentError("COMSOL volume IDs must be integers; got $id"))
        material isa _StructuralMaterial || throw(ArgumentError(
            "material for COMSOL volume $id must be an SVKMaterial or AnisotropicMaterial"))
        name = _comsol_domain_cellset(id)
        haskey(cellsets, name) || throw(ArgumentError("unknown COMSOL volume ID $id (no '$name' cell set)"))
        for cell in cellsets[name]
            domains[cell] === nothing || throw(ArgumentError("cell $cell belongs to multiple material domains"))
            domains[cell] = id
        end
    end
    unassigned = findfirst(isnothing, domains)
    unassigned === nothing || throw(ArgumentError(
        "no material assigned to cell $unassigned; export volume entity IDs and supply a material for every COMSOL domain"))

    partitions = Dict{Tuple{DataType, Int}, Vector{Int}}()
    for (cell, id) in enumerate(domains)
        push!(get!(Vector{Int}, partitions, (typeof(cells[cell]), id::Int)), cell)
    end
    return Tuple((; ids, material = materials[id])
                 for ((_, id), ids) in sort!(collect(partitions); by = p -> first(last(p))))
end

# The common body: `clamped` is a node set or a facet set, which Ferrite's `Dirichlet`
# accepts alike, and `dirichlet_label` is what `info` records about it.
function _mechanical_model(grid::Ferrite.Grid, clamped, dirichlet_label;
        material, damping, fe_order, quad_order)
    cells = Ferrite.getcells(grid)
    isempty(cells) && throw(ArgumentError("cannot assemble an empty structural grid"))
    material = material isa AbstractDict ? copy(material) : material
    partitions = _material_groups(grid, cells, material)
    mixed = length(partitions) > 1
    dof_handler = DofHandler(grid)
    groups = map(partitions) do partition
        ids = partition.ids
        cell = cells[first(ids)]
        refshape = _refshape(cell)
        displacement_interpolation = Lagrange{refshape, fe_order}()^3
        order = isnothing(quad_order) ? default_quad_order(refshape, fe_order) : quad_order
        quadrature_rule = QuadratureRule{refshape}(order)
        _check_mass_quadrature(refshape, fe_order, quadrature_rule, order)
        geometry_interpolation = Ferrite.geometric_interpolation(typeof(cell))
        cell_values = CellValues(quadrature_rule, displacement_interpolation, geometry_interpolation)
        handler = mixed ? SubDofHandler(dof_handler, ids) : dof_handler
        add!(handler, :u, displacement_interpolation)
        (; handler, cell_values, displacement_interpolation, geometry_interpolation,
            refshape, quad_order = order, material = partition.material)
    end
    close!(dof_handler)

    constraints = ConstraintHandler(dof_handler)
    add!(constraints, Dirichlet(:u, clamped, (x, t) -> zeros(3), [1, 2, 3]))
    close!(constraints)
    update!(constraints, 0.0)

    K_full = allocate_matrix(dof_handler)
    M_full = allocate_matrix(dof_handler)
    for (i, group) in enumerate(groups)
        svk_assemble_KM!(K_full, M_full, group.handler, group.cell_values, group.material;
            fillzero = i == 1)
    end

    free = sort(setdiff(1:ndofs(dof_handler), constraints.prescribed_dofs))
    dof_to_free = Dict(d => i for (i, d) in enumerate(free))
    n_free = length(free)

    K = K_full[free, free]
    M = M_full[free, free]
    C = damping.α * M + damping.β * K

    function factory(deg::Int)
        terms = map(groups) do group
            svk_nonlinearity(deg, group.handler, group.cell_values, dof_to_free, n_free, group.material)
        end
        return mixed ? terms : only(terms)
    end

    group_value(key) = mixed ? map(g -> getproperty(g, key), groups) :
                       getproperty(only(groups), key)
    # (K, C, M): DERIVATIVE order, not the order they were assembled in.
    return AssembledMechanicalModel((K, C, M), factory, (2, 3), material, damping,
        (n_dofs = n_free, n_dofs_total = ndofs(dof_handler), backend = "Ferrite",
            fe_order = fe_order, quad_order = group_value(:quad_order), dirichlet = dirichlet_label,
            dof_handler = dof_handler, cell_values = group_value(:cell_values),
            displacement_interpolation = group_value(:displacement_interpolation),
            geometry_interpolation = group_value(:geometry_interpolation), cell_groups = groups,
            dof_to_free = dof_to_free))
end

_term_tuple(term) = (term,)
_term_tuple(terms::Tuple) = terms
_nonlinear_terms(m) = Tuple(t for d in m.nonlinear_degrees for t in _term_tuple(m.term_factory(d)))
