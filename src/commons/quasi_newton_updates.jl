@doc """
    AbstractQuasiNewtonDirectionUpdate

An abstract representation of a Quasi Newton update rule to determine the next direction
given current [`QuasiNewtonState`](@ref).

All subtypes should be functors as well, callable as `H(mp, st)` and in-place as `H(η, mp, st)`,
given an `AbstractManoptProblem` `mp` and a [`QuasiNewtonState`](@ref) `st`, to compute a new update direction.
"""
abstract type AbstractQuasiNewtonDirectionUpdate end

get_message(::AbstractQuasiNewtonDirectionUpdate) = ""

"""
    initialize_update!(s::AbstractQuasiNewtonDirectionUpdate)

Initialize direction update. By default no change is made.
"""
initialize_update!(s::AbstractQuasiNewtonDirectionUpdate) = s

@doc """
    AbstractQuasiNewtonUpdateRule

Specify a type for the different [`AbstractQuasiNewtonDirectionUpdate`](@ref)s.

For a [`QuasiNewtonMatrixDirectionUpdate`](@ref) there are several different updates to the matrix,
while the [`QuasiNewtonLimitedMemoryDirectionUpdate`](@ref) implements [`InverseBFGS`](@ref) only.
"""
abstract type AbstractQuasiNewtonUpdateRule end

@doc """
    BFGS <: AbstractQuasiNewtonUpdateRule

indicates in [`AbstractQuasiNewtonDirectionUpdate`](@ref) that the Riemannian BFGS update is used in the Riemannian quasi-Newton method, see [HuangGallivanAbsil:2015](@cite).

Denote by ``$(_tex(:widetilde, "H"))_k^$(_tex(:rm, "BFGS"))`` the operator concatenated with a vector transport and its inverse before and after to act on ``p_{k+1} = R_{p_k}(α_k η_k)``.
Then the update formula reads

```math
H^$(_tex(:rm, "BFGS"))_{k+1} = $(_tex(:widetilde, "H"))^$(_tex(:rm, "BFGS"))_k  + $(_tex(:frac, "y_k y^{$(_tex(:rm, "T"))}_k ", "s^{$(_tex(:rm, "T"))}_k y_k")) - $(_tex(:frac, "$(_tex(:widetilde, "H"))^$(_tex(:rm, "BFGS"))_k s_k s^{$(_tex(:rm, "T"))}_k $(_tex(:widetilde, "H"))^$(_tex(:rm, "BFGS"))_k ", " s^{$(_tex(:rm, "T"))}_k $(_tex(:widetilde, "H"))^$(_tex(:rm, "BFGS"))_k s_k"))
```

where ``s_k`` and ``y_k`` are the coordinate vectors with respect to the current basis (from [`QuasiNewtonState`](@ref)) of

```math
T^{S}_{p_k, α_k η_k}(α_k η_k) $(_tex(:quad))$(_tex(:text, " and "))$(_tex(:quad))
$(_tex(:grad))f(p_{k+1}) - T^{S}_{p_k, α_k η_k}($(_tex(:grad))f(p_k)) ∈ T_{p_{k+1}} $(_math(:Manifold)),
```

respectively.
"""
struct BFGS <: AbstractQuasiNewtonUpdateRule end

@doc """
    InverseBFGS <: AbstractQuasiNewtonUpdateRule

indicates in [`AbstractQuasiNewtonDirectionUpdate`](@ref) that the inverse Riemannian BFGS update is used in the Riemannian quasi-Newton method, see [HuangGallivanAbsil:2015](@cite).

Denote by ``$(_tex(:widetilde, "B"))_k^$(_tex(:rm, "BFGS"))`` the operator concatenated with a vector transport and its inverse before and after to act on ``p_{k+1} = R_{p_k}(α_k η_k)``.
Then the update formula reads

```math
B^$(_tex(:rm, "BFGS"))_{k+1}  = $(_tex(:Bigl))(
  $(_tex(:Id))_{T_{p_{k+1}} $(_math(:Manifold))} - $(_tex(:frac, "s_k y^{$(_tex(:rm, "T"))}_k ", "s^{$(_tex(:rm, "T"))}_k y_k"))
$(_tex(:Bigr)))
$(_tex(:widetilde, "B"))^$(_tex(:rm, "BFGS"))_k
$(_tex(:Bigl))(
  $(_tex(:Id))_{T_{p_{k+1}} $(_math(:Manifold))} - $(_tex(:frac, "y_k s^{$(_tex(:rm, "T"))}_k ", "s^{$(_tex(:rm, "T"))}_k y_k"))
$(_tex(:Bigr))) + $(_tex(:frac, "s_k s^{$(_tex(:rm, "T"))}_k", "s^{$(_tex(:rm, "T"))}_k y_k"))
```

where ``s_k`` and ``y_k`` are the coordinate vectors with respect to the current basis (from [`QuasiNewtonState`](@ref)) of

```math
T^{S}_{p_k, α_k η_k}(α_k η_k) $(_tex(:quad))$(_tex(:text, "and"))$(_tex(:quad))
$(_tex(:grad))f(p_{k+1}) - T^{S}_{p_k, α_k η_k}($(_tex(:grad))f(p_k)) ∈ T_{p_{k+1}} $(_math(:Manifold)),
```

respectively.
"""
struct InverseBFGS <: AbstractQuasiNewtonUpdateRule end

@doc """
    DFP <: AbstractQuasiNewtonUpdateRule

indicates in an [`AbstractQuasiNewtonDirectionUpdate`](@ref) that the Riemannian DFP update is used in the Riemannian quasi-Newton method, see [HuangGallivanAbsil:2015](@cite).

Denote by ``$(_tex(:widetilde, "H"))_k^$(_tex(:rm, "DFP"))`` the operator concatenated with a vector transport and its inverse before and after to act on ``p_{k+1} = R_{p_k}(α_k η_k)``.
Then the update formula reads

```math
H^$(_tex(:rm, "DFP"))_{k+1} = $(_tex(:Bigl))(
  $(_tex(:Id))_{T_{p_{k+1}} $(_math(:Manifold))} - $(_tex(:frac, "y_k s^{$(_tex(:rm, "T"))}_k", "s^{$(_tex(:rm, "T"))}_k y_k"))
$(_tex(:Bigr)))
$(_tex(:widetilde, "H"))^$(_tex(:rm, "DFP"))_k
$(_tex(:Bigl))(
  $(_tex(:Id))_{T_{p_{k+1}} $(_math(:Manifold))} - $(_tex(:frac, "s_k y^{$(_tex(:rm, "T"))}_k", "s^{$(_tex(:rm, "T"))}_k y_k"))
$(_tex(:Bigr))) + $(_tex(:frac, "y_k y^{$(_tex(:rm, "T"))}_k", "s^{$(_tex(:rm, "T"))}_k y_k"))
```

where ``s_k`` and ``y_k`` are the coordinate vectors with respect to the current basis (from [`QuasiNewtonState`](@ref)) of

```math
T^{S}_{p_k, α_k η_k}(α_k η_k) $(_tex(:quad))$(_tex(:text, "and"))$(_tex(:quad))
$(_tex(:grad))f(p_{k+1}) - T^{S}_{p_k, α_k η_k}($(_tex(:grad))f(p_k)) ∈ T_{p_{k+1}} $(_math(:Manifold)),
```

respectively.
"""
struct DFP <: AbstractQuasiNewtonUpdateRule end

@doc """
    InverseDFP <: AbstractQuasiNewtonUpdateRule

indicates in [`AbstractQuasiNewtonDirectionUpdate`](@ref) that the inverse Riemannian DFP update is used in the Riemannian quasi-Newton method, see [HuangGallivanAbsil:2015](@cite).

Denote by ``$(_tex(:widetilde, "B"))_k^$(_tex(:rm, "DFP"))`` the operator concatenated with a vector transport and its inverse before and after to act on ``p_{k+1} = R_{p_k}(α_k η_k)``.
Then the update formula reads

```math
B^$(_tex(:rm, "DFP"))_{k+1} = $(_tex(:widetilde, "B"))^$(_tex(:rm, "DFP"))_k + $(_tex(:frac, "s_k s^{$(_tex(:rm, "T"))}_k", "s^{$(_tex(:rm, "T"))}_k y_k"))
  - $(_tex(:frac, "$(_tex(:widetilde, "B"))^$(_tex(:rm, "DFP"))_k y_k y^{$(_tex(:rm, "T"))}_k $(_tex(:widetilde, "B"))^$(_tex(:rm, "DFP"))_k", "y^{$(_tex(:rm, "T"))}_k $(_tex(:widetilde, "B"))^$(_tex(:rm, "DFP"))_k y_k"))
```

where ``s_k`` and ``y_k`` are the coordinate vectors with respect to the current basis (from [`QuasiNewtonState`](@ref)) of

```math
T^{S}_{p_k, α_k η_k}(α_k η_k) $(_tex(:quad))$(_tex(:text, "and"))$(_tex(:quad))
$(_tex(:grad))f(p_{k+1}) - T^{S}_{p_k, α_k η_k}($(_tex(:grad))f(p_k)) ∈ T_{p_{k+1}} $(_math(:Manifold)),
```

respectively.
"""
struct InverseDFP <: AbstractQuasiNewtonUpdateRule end

@doc """
    SR1 <: AbstractQuasiNewtonUpdateRule

indicates in [`AbstractQuasiNewtonDirectionUpdate`](@ref) that the Riemannian SR1 update is used in the Riemannian quasi-Newton method, see [HuangAbsilGallivan:2015](@cite).

Denote by ``$(_tex(:widetilde, "H"))_k^{$(_tex(:rm, "SR1"))}`` the operator concatenated with a vector transport and its inverse before and after to act on ``p_{k+1} = R_{p_k}(α_k η_k)``.
Then the update formula reads

```math
H^{$(_tex(:rm, "SR1"))}_{k+1} = $(_tex(:widetilde, "H"))^{$(_tex(:rm, "SR1"))}_k
+ $(
    _tex(
        :frac,
        "(y_k - $(_tex(:widetilde, "H"))^{$(_tex(:rm, "SR1"))}_k s_k) (y_k - $(_tex(:widetilde, "H"))^{$(_tex(:rm, "SR1"))}_k s_k)^{$(_tex(:rm, "T"))}",
        "(y_k - $(_tex(:widetilde, "H"))^{$(_tex(:rm, "SR1"))}_k s_k)^{$(_tex(:rm, "T"))} s_k",
    )
)
```

where ``s_k`` and ``y_k`` are the coordinate vectors with respect to the current basis (from [`QuasiNewtonState`](@ref)) of

```math
T^{S}_{p_k, α_k η_k}(α_k η_k) $(_tex(:quad))$(_tex(:text, "and"))$(_tex(:quad))
$(_tex(:grad))f(p_{k+1}) - T^{S}_{p_k, α_k η_k}($(_tex(:grad))f(p_k)) ∈ T_{p_{k+1}} $(_math(:Manifold)),
```

respectively.

This method can be stabilized by only performing the update if the absolute value of the denominator is at least
``r$(_tex(:norm, "s_k"; index = "p_{k+1}"))$(_tex(:norm, "y_k - $(_tex(:widetilde, "H"))^{$(_tex(:rm, "SR1"))}_k s_k"; index = "p_{k+1}"))``
for some ``r>0``. For more details, see Section 6.2 in [NocedalWright:2006](@cite).

# Constructor
    SR1(r::Real=-1.0)

Generate the `SR1` update.
"""
struct SR1 <: AbstractQuasiNewtonUpdateRule
    r::Float64
    SR1(r::Real = -1.0) = new(r)
end

@doc """
    InverseSR1 <: AbstractQuasiNewtonUpdateRule

indicates in [`AbstractQuasiNewtonDirectionUpdate`](@ref) that the inverse Riemannian SR1 update is used in the Riemannian quasi-Newton method.

Denote by ``$(_tex(:widetilde, "B"))_k^{$(_tex(:rm, "SR1"))}`` the operator concatenated with a vector transport and its inverse before and after to act on ``p_{k+1} = R_{p_k}(α_k η_k)``.
Then the update formula reads

```math
B^{$(_tex(:rm, "SR1"))}_{k+1} = $(_tex(:widetilde, "B"))^{$(_tex(:rm, "SR1"))}_k
+ $(
    _tex(
        :frac,
        "(s_k - $(_tex(:widetilde, "B"))^{$(_tex(:rm, "SR1"))}_k y_k) (s_k - $(_tex(:widetilde, "B"))^{$(_tex(:rm, "SR1"))}_k y_k)^{$(_tex(:rm, "T"))}",
        "(s_k - $(_tex(:widetilde, "B"))^{$(_tex(:rm, "SR1"))}_k y_k)^{$(_tex(:rm, "T"))} y_k"
    )
)
```

where ``s_k`` and ``y_k`` are the coordinate vectors with respect to the current basis (from [`QuasiNewtonState`](@ref)) of

```math
T^{S}_{p_k, α_k η_k}(α_k η_k) $(_tex(:quad))$(_tex(:text, "and"))$(_tex(:quad))
$(_tex(:grad))f(p_{k+1}) - T^{S}_{p_k, α_k η_k}($(_tex(:grad))f(p_k)) ∈ T_{p_{k+1}} $(_math(:Manifold)),
```

respectively.

This method can be stabilized by only performing the update if the absolute value of the denominator is at least
``r$(_tex(:norm, "y_k"; index = "p_{k+1}"))$(_tex(:norm, "s_k - $(_tex(:widetilde, "B"))^{$(_tex(:rm, "SR1"))}_k y_k"; index = "p_{k+1}"))``
for some ``r>0``. For more details, see Section 6.2 in [NocedalWright:2006](@cite).

# Constructor
    InverseSR1(r::Real=-1.0)

Generate the `InverseSR1`.
"""
struct InverseSR1 <: AbstractQuasiNewtonUpdateRule
    r::Float64
    InverseSR1(r::Real = -1.0) = new(r)
end

@doc """
    Broyden <: AbstractQuasiNewtonUpdateRule

indicates in [`AbstractQuasiNewtonDirectionUpdate`](@ref) that the Riemannian Broyden update is used in the Riemannian quasi-Newton method, which is a convex combination of [`BFGS`](@ref) and [`DFP`](@ref), see [HuangGallivanAbsil:2015](@cite).

Denote by ``$(_tex(:widetilde, "H"))_k^$(_tex(:rm, "Br"))`` the operator concatenated with a vector transport and its inverse before and after to act on ``p_{k+1} = R_{p_k}(α_k η_k)``.
Then the update formula reads

```math
H^{$(_tex(:rm, "Br"))}_{k+1}
=   $(_tex(:widetilde, "H"))^{$(_tex(:rm, "Br"))}_k - $(
    _tex(
        :frac,
        "$(_tex(:widetilde, "H"))^{$(_tex(:rm, "Br"))}_k s_k s^{$(_tex(:rm, "T"))}_k $(_tex(:widetilde, "H"))^{$(_tex(:rm, "Br"))}_k",
        "s^{$(_tex(:rm, "T"))}_k $(_tex(:widetilde, "H"))^{$(_tex(:rm, "Br"))}_k s_k"
    )
) + $(_tex(:frac, "y_k y^{$(_tex(:rm, "T"))}_k", "s^{$(_tex(:rm, "T"))}_k y_k"))
    + φ_k s^{$(_tex(:rm, "T"))}_k $(_tex(:widetilde, "H"))^{$(_tex(:rm, "Br"))}_k s_k
    $(_tex(:Bigl))(
        $(_tex(:frac, "y_k", "s^{$(_tex(:rm, "T"))}_k y_k")) - $(_tex(:frac, "$(_tex(:widetilde, "H"))^{$(_tex(:rm, "Br"))}_k s_k", "s^{$(_tex(:rm, "T"))}_k $(_tex(:widetilde, "H"))^{$(_tex(:rm, "Br"))}_k s_k"))
  $(_tex(:Bigr)))
  $(_tex(:Bigl))(
        $(_tex(:frac, "y_k", "s^{$(_tex(:rm, "T"))}_k y_k")) - $(_tex(:frac, "$(_tex(:widetilde, "H"))^{$(_tex(:rm, "Br"))}_k s_k", "s^{$(_tex(:rm, "T"))}_k $(_tex(:widetilde, "H"))^{$(_tex(:rm, "Br"))}_k s_k"))
  $(_tex(:Bigr)))^{$(_tex(:rm, "T"))}
```

where ``s_k`` and ``y_k`` are the coordinate vectors with respect to the current basis (from [`QuasiNewtonState`](@ref)) of

```math
T^{S}_{p_k, α_k η_k}(α_k η_k) $(_tex(:quad))$(_tex(:text, "and"))$(_tex(:quad))
$(_tex(:grad))f(p_{k+1}) - T^{S}_{p_k, α_k η_k}($(_tex(:grad))f(p_k)) ∈ T_{p_{k+1}} $(_math(:Manifold)),
```

respectively, and ``φ_k`` is the Broyden factor which is `:constant` by default but can also be set to `:Davidon`, see [HuangGallivanAbsil:2015; Equation (7.6)](@cite).

# Constructor
    Broyden(φ, update_rule::Symbol = :constant)
"""
mutable struct Broyden <: AbstractQuasiNewtonUpdateRule
    φ::Float64
    update_rule::Symbol
end
Broyden(φ::Real) = Broyden(φ, :constant)

@doc """
    InverseBroyden <: AbstractQuasiNewtonUpdateRule

Indicates in [`AbstractQuasiNewtonDirectionUpdate`](@ref) that the Riemannian Broyden update
is used in the Riemannian quasi-Newton method, which is a convex combination
of [`InverseBFGS`](@ref) and [`InverseDFP`](@ref).
See [HuangGallivanAbsil:2015](@cite).

Denote by ``$(_tex(:widetilde, "B"))_k^{$(_tex(:rm, "Br"))}`` the operator concatenated with a vector transport
and its inverse before and after to act on ``p_{k+1} = R_{p_k}(α_k η_k)``.
Then the update formula reads

```math
B^{$(_tex(:rm, "Br"))}_{k+1}
= $(_tex(:widetilde, "B"))^{$(_tex(:rm, "Br"))}_k
   - $(
    _tex(
        :frac,
        "$(_tex(:widetilde, "B"))^{$(_tex(:rm, "Br"))}_k y_k y^{$(_tex(:rm, "T"))}_k $(_tex(:widetilde, "B"))^{$(_tex(:rm, "Br"))}_k",
        "y^{$(_tex(:rm, "T"))}_k $(_tex(:widetilde, "B"))^{$(_tex(:rm, "Br"))}_k y_k"
    )
)
    + $(_tex(:frac, "s_k s^{$(_tex(:rm, "T"))}_k", "s^{$(_tex(:rm, "T"))}_k y_k"))
    + φ_k y^{$(_tex(:rm, "T"))}_k $(_tex(:widetilde, "B"))^{$(_tex(:rm, "Br"))}_k y_k
    $(_tex(:Bigl))(
        $(_tex(:frac, "s_k", "s^{$(_tex(:rm, "T"))}_k y_k"))
        - $(_tex(:frac, "$(_tex(:widetilde, "B"))^{$(_tex(:rm, "Br"))}_k y_k", "y^{$(_tex(:rm, "T"))}_k $(_tex(:widetilde, "B"))^{$(_tex(:rm, "Br"))}_k y_k"))
    $(_tex(:Bigr)))
    $(_tex(:Bigl))(
        $(_tex(:frac, "s_k", "s^{$(_tex(:rm, "T"))}_k y_k"))
        - $(_tex(:frac, "$(_tex(:widetilde, "B"))^{$(_tex(:rm, "Br"))}_k y_k", "y^{$(_tex(:rm, "T"))}_k $(_tex(:widetilde, "B"))^{$(_tex(:rm, "Br"))}_k y_k"))
     $(_tex(:Bigr)))^{$(_tex(:rm, "T"))}
```

where ``s_k`` and ``y_k`` are the coordinate vectors with respect to the current basis (from [`QuasiNewtonState`](@ref)) of

```math
T^{S}_{p_k, α_k η_k}(α_k η_k) $(_tex(:quad))$(_tex(:text, "and"))$(_tex(:quad))
$(_tex(:grad))f(p_{k+1}) - T^{S}_{p_k, α_k η_k}($(_tex(:grad))f(p_k)) ∈ T_{p_{k+1}} $(_math(:Manifold)),
```

respectively, and ``φ_k`` is the Broyden factor which is `:constant` by default but can also be set to `:InverseDavidon`, see [HuangGallivanAbsil:2015; Equation (7.6)](@cite).

# Constructor
    InverseBroyden(φ, update_rule::Symbol = :constant)
"""
mutable struct InverseBroyden <: AbstractQuasiNewtonUpdateRule
    φ::Float64
    update_rule::Symbol
end
InverseBroyden(φ::Real) = InverseBroyden(φ, :constant)

_doc_QN_H_update = "``H_k ↦ H_{k+1}``"
_doc_QN_B_update = "``B_k ↦ B_{k+1}``"
_doc_QN_H_full_system = """
```math
$(_tex(:text, "Solve"))$(_tex(:quad)) H_k $(_tex(:hat, "η_k")) = - $(_tex(:widehat, "$(_tex(:grad))f(p_k)")),
```
"""
_doc_QN_B_full_system = """
```math
$(_tex(:hat, "η_k")) = - B_k $(_tex(:widehat, "$(_tex(:grad))f(p_k)")),
```
"""

"""
    QuasiNewtonPreconditioner{F}

A preconditioner for the quasi-Newton direction updates, see [`quasi_Newton`](@ref).

For a [`QuasiNewtonMatrixDirectionUpdate`](@ref) it is applied to the gradient before the matrix is
applied (or the linear system is solved).
For a [`QuasiNewtonLimitedMemoryDirectionUpdate`](@ref) it takes the place of the initial operator
inside the two-loop recursion.

# Fields

* `preconditioner!::F`: the preconditioner function

# Constructors

    QuasiNewtonPreconditioner(preconditioner)

Wrap `preconditioner` for use in a [`QuasiNewtonState`](@ref).

# Input

* `preconditioner`:   preconditioner function, either as a `(M, p, X) -> Y` allocating or `(M, Y, p, X) -> Y` mutating function

# Keyword arguments
$(_kwargs(:evaluation))
"""
struct QuasiNewtonPreconditioner{F}
    preconditioner!::F
    function QuasiNewtonPreconditioner(preconditioner::F; evaluation::AbstractEvaluationType = AllocatingEvaluation()) where {F}
        preconditioner_ = maybe_wrap_function(preconditioner, evaluation)
        return new{typeof(preconditioner_)}(preconditioner_)
    end
end
function (pg::QuasiNewtonPreconditioner)(
        X, mp::AbstractManoptProblem, s::AbstractGradientSolverState
    )
    M = get_manifold(mp)
    p = get_iterate(s)
    return pg.preconditioner!(M, X, p, X)
end


@doc """
    QuasiNewtonMatrixDirectionUpdate <: AbstractQuasiNewtonDirectionUpdate

The `QuasiNewtonMatrixDirectionUpdate` represent a quasi-Newton update rule,
where the operator is stored as a matrix. A distinction is made between the update of the
approximation of the Hessian, $_doc_QN_H_update, and the update of the approximation
of the Hessian inverse, $_doc_QN_B_update.
For the first case, the coordinates of the search direction ``η_k`` with respect to
a basis ``$(_math(:Sequence, "b", "i", "1", "n"))`` are determined by solving a linear system of equations

$_doc_QN_H_full_system

where ``H_k`` is the matrix representing the operator with respect to the basis ``$(_math(:Sequence, "b", "i", "1", "n"))``
and ``$(_tex(:widehat, "$(_tex(:grad)) f(p_k)"))`` represents the coordinates of the gradient of
the objective function ``f`` in ``p_k`` with respect to the basis ``$(_math(:Sequence, "b", "i", "1", "n"))``.
If a method is chosen where Hessian inverse is approximated, the coordinates of the search
direction ``η_k`` with respect to a basis ``$(_math(:Sequence, "b", "i", "1", "n"))`` are obtained simply by
matrix-vector multiplication

$_doc_QN_B_full_system

where ``B_k`` is the matrix representing the operator with respect to the basis ``$(_math(:Sequence, "b", "i", "1", "n"))``
and ``$(_tex(:widehat, "$(_tex(:grad)) f(p_k)"))`` again represents the coordinates of the gradient of ``f`` in ``p_k``. In the end, the search direction ``η_k`` is
generated from the coordinates ``$(_tex(:hat, "η"))_k`` and the vectors of the basis ``$(_math(:Sequence, "b", "i", "1", "n"))``
in both variants.
The [`AbstractQuasiNewtonUpdateRule`](@ref) indicates which quasi-Newton update rule is used.
In all of them, the Euclidean update formula is used to generate the matrix ``H_{k+1}``
and ``B_{k+1}``, and the basis ``$(_math(:Sequence, "b", "i", "1", "n"))`` is transported into the upcoming tangent
space ``$(_math(:TangentSpace; p = "p_{k+1}"))``, preferably with an isometric vector transport, or generated there.

# Provided functors

* `(mp::AbstractManoptProblem, st::QuasiNewtonState) -> η` to compute the update direction
* `(η, mp::AbstractManoptProblem, st::QuasiNewtonState) -> η` to compute the update direction in-place of `η`

# Fields

* `basis`:                  an `AbstractBasis` to use in the tangent spaces
* `matrix`:                 the matrix which represents the approximating operator.
* `initial_scale`:          at the first update the stored matrix of the [`InverseBFGS`](@ref), [`BFGS`](@ref), [`InverseDFP`](@ref) and [`DFP`](@ref) rules is multiplied once by this factor times ``⟨s_1,y_1⟩/‖y_1‖^2``, ``‖y_1‖^2/⟨s_1,y_1⟩``, ``‖s_1‖^2/⟨s_1,y_1⟩`` and ``⟨s_1,y_1⟩/‖s_1‖^2``, respectively
* `update`:                 a [`AbstractQuasiNewtonUpdateRule`](@ref).
$(_fields(:vector_transport_method))

# Constructor

    QuasiNewtonMatrixDirectionUpdate(
        M::AbstractManifold,
        update,
        basis::B=default_basis(M),
        m=Matrix{Float64}(I, manifold_dimension(M), manifold_dimension(M));
        kwargs...
    )

## Keyword arguments

* `initial_scale=1.0` – this can also be deactivated by passing `nothing`.
$(_kwargs(:vector_transport_method))

Generate the Update rule with defaults from a manifold and the names corresponding to the fields.

# See also

[`QuasiNewtonLimitedMemoryDirectionUpdate`](@ref),
[`QuasiNewtonCautiousDirectionUpdate`](@ref),
[`AbstractQuasiNewtonDirectionUpdate`](@ref),
"""
mutable struct QuasiNewtonMatrixDirectionUpdate{
        NT <: AbstractQuasiNewtonUpdateRule,
        B <: AbstractBasis,
        VT <: AbstractVectorTransportMethod,
        M <: AbstractMatrix,
        F <: Union{<:Real, Nothing},
    } <: AbstractQuasiNewtonDirectionUpdate
    basis::B
    matrix::M
    initial_scale::F
    update::NT
    vector_transport_method::VT
end
function status_summary(d::QuasiNewtonMatrixDirectionUpdate; context::Symbol = :default)
    (context === :short) && return repr(d)
    scale = isnothing(d.initial_scale) ? "deactivated" : "$(d.initial_scale)"
    (context === :inline) &&
        return "A quasi Newton direction update using $(d.update), stored as a matrix."
    return """
    A quasi Newton direction update stored as a matrix

    ## Parameters
    * update rule:             $(_MANOPT_INDENT)$(d.update)
    * basis:                   $(_MANOPT_INDENT)$(d.basis)
    * initial scaling:         $(_MANOPT_INDENT)$(scale)
    * matrix size:             $(_MANOPT_INDENT)$(size(d.matrix, 1))×$(size(d.matrix, 2))
    * vector transport method: $(_MANOPT_INDENT)$(d.vector_transport_method)
    """
end
function show(io::IO, d::QuasiNewtonMatrixDirectionUpdate)
    return print(
        io,
        "QuasiNewtonMatrixDirectionUpdate(M, $(d.update), $(d.basis), $(d.matrix); initial_scale = $(d.initial_scale), vector_transport_method = $(d.vector_transport_method))",
    )
end
function QuasiNewtonMatrixDirectionUpdate(
        M::AbstractManifold,
        update::U,
        basis::B = default_basis(M),
        m::MT = Matrix{Float64}(I, manifold_dimension(M), manifold_dimension(M));
        initial_scale::F = 1.0,
        vector_transport_method::V = default_vector_transport_method(M),
    ) where {
        U <: AbstractQuasiNewtonUpdateRule,
        MT <: AbstractMatrix,
        B <: AbstractBasis,
        V <: AbstractVectorTransportMethod,
        F <: Union{<:Real, Nothing},
    }
    return QuasiNewtonMatrixDirectionUpdate{U, B, V, MT, F}(
        basis, m, initial_scale, update, vector_transport_method
    )
end
function (d::QuasiNewtonMatrixDirectionUpdate)(mp::AbstractManoptProblem, st)
    r = zero_vector(get_manifold(mp), get_iterate(st))
    return d(r, mp, st)
end
function (d::QuasiNewtonMatrixDirectionUpdate{T})(
        r, mp::AbstractManoptProblem, st
    ) where {T <: Union{InverseBFGS, InverseDFP, InverseSR1, InverseBroyden}}
    M = get_manifold(mp)
    p = get_iterate(st)
    X = get_gradient(st)
    copyto!(M, r, p, X)
    st.preconditioner(r, mp, st)
    get_vector!(M, r, p, -d.matrix * get_coordinates(M, p, r, d.basis), d.basis)
    return r
end
function (d::QuasiNewtonMatrixDirectionUpdate{T})(
        r, mp::AbstractManoptProblem, st
    ) where {T <: Union{BFGS, DFP, SR1, Broyden}}
    M = get_manifold(mp)
    p = get_iterate(st)
    X = get_gradient(st)
    copyto!(M, r, p, X)
    st.preconditioner(r, mp, st)
    get_vector!(M, r, p, -d.matrix \ get_coordinates(M, p, r, d.basis), d.basis)
    return r
end
function initialize_update!(d::QuasiNewtonMatrixDirectionUpdate)
    copyto!(d.matrix, I)
    return d
end
"""
    hessian_value_diag(d::QuasiNewtonMatrixDirectionUpdate, M, p, X)

Evaluate the quadratic form associated with the stored quasi-Newton matrix.
Returns the scalar ``c^{$(_tex(:transp))} B c`` where ``c`` are the coordinates of the
tangent vector `X` at `p` (in the basis `d.basis`) and ``B`` is `d.matrix`.
"""
function hessian_value_diag(d::QuasiNewtonMatrixDirectionUpdate{T}, M::AbstractManifold, p, X) where {T <: Union{BFGS, DFP, SR1, Broyden}}
    c = get_coordinates(M, p, X, d.basis)
    return dot(c, d.matrix, c)
end

"""
    hessian_value_diag(d::QuasiNewtonMatrixDirectionUpdate, M, p, X::UnitVector)

Evaluate the quadratic form associated with the stored quasi-Newton matrix.
Returns the scalar ``c^{$(_tex(:transp))} B c`` where ``c`` are the coordinates of the
[`UnitVector`](@ref) `X` at `p` (in the basis `d.basis`) and ``B`` is `d.matrix`.
"""
function hessian_value_diag(d::QuasiNewtonMatrixDirectionUpdate{T}, M::AbstractManifold, p, X::UnitVector) where {T <: Union{BFGS, DFP, SR1, Broyden}}
    b = to_coordinate_index(M, X, d.basis)
    return d.matrix[b, b]
end
"""
    hessian_value(d::QuasiNewtonMatrixDirectionUpdate, M, p, X::UnitVector, Y)

Evaluate the quadratic form associated with the stored quasi-Newton matrix.
Returns the scalar ``c_b^{$(_tex(:transp))} B c`` where ``c_b`` are the coordinates of the
[`UnitVector`](@ref) `X` at `p` (assumed to correspond to the basis `d.basis`),
``c`` are the coordinates of the tangent vector `Y` at `p` (in the basis `d.basis`)
and ``B`` is `d.matrix`.
"""
function hessian_value(d::QuasiNewtonMatrixDirectionUpdate{T}, M::AbstractManifold, p, X::UnitVector, Y) where {T <: Union{BFGS, DFP, SR1, Broyden}}
    b = to_coordinate_index(M, X, d.basis)
    return dot(d.matrix[b, :], get_coordinates(M, p, Y, d.basis))
end

_doc_QN_B = """
```math
$(_tex(:Cal, "B"))_k^{(0)}[⋅]
= $(_tex(:frac, "$(_tex(:inner, "s_{k-1}", "y_{k-1}"; index = "p_k"))", "$(_tex(:inner, "y_{k-1}", "y_{k-1}"; index = "p_k"))"))$(_tex(:Id))_{$(_math(:TangentSpace))}[⋅]
```
"""

@doc """
    QuasiNewtonLimitedMemoryDirectionUpdate <: AbstractQuasiNewtonDirectionUpdate

This [`AbstractQuasiNewtonDirectionUpdate`](@ref) represents the limited-memory Riemannian BFGS update.

The approximating operator is represented by ``m`` stored pairs of tangent
vectors ``$(_math(:Sequence, "$(_tex(:widetilde, "s"))", "i", "k-m", "k-1"))`` and ``$(_math(:Sequence, "$(_tex(:widetilde, "y"))", "i", "k-m", "k-1"))``
in the ``k``-th iteration. For the calculation of the search direction ``X_k``, the generalization
of the two-loop recursion is used (see [HuangGallivanAbsil:2015](@cite)),
since it only requires inner products and linear combinations of tangent vectors in ``$(_math(:TangentSpace; p = "p_k"))``.
For that the stored pairs of tangent vectors ``s_i, y_i``,
the gradient ``$(_tex(:grad)) f(p_k)`` of the objective function ``f`` in ``p_k``
and the positive definite self-adjoint operator

$(_doc_QN_B)

are used. The two-loop recursion can be understood as that the [`InverseBFGS`](@ref) update
is executed ``m`` times in a row on ``$(_tex(:Cal, "B"))^{(0)}_k[⋅]`` using the tangent vectors ``$(_tex(:widehat, "s"))_i,$(_tex(:widehat, "y"))_i``,
and in the same time the resulting operator ``$(_tex(:Cal, "B"))^{$(_tex(:rm, "LRBFGS"))}_k [⋅]`` is directly applied on ``$(_tex(:grad))f(p_k)``.
When updating there are two cases: if there is still free memory, ``k < m``, the previously
stored vector pairs ``$(_tex(:widehat, "s"))_i,$(_tex(:widehat, "y"))_i`` have to be
transported into the upcoming tangent space ``$(_math(:TangentSpace; p = "p_{k+1}"))``.
If there is no free memory, the oldest pair ``$(_tex(:widehat, "s"))_i,$(_tex(:widehat, "y"))_i``
has to be discarded and then all the remaining vector pairs ``$(_tex(:widehat, "s"))_i,$(_tex(:widehat, "y"))_i``
are transported into the tangent space ``$(_math(:TangentSpace; p = "p_{k+1}"))``.
After that the new values ``s_k = $(_tex(:widehat, "s"))_k = T^{S}_{p_k, α_k η_k}(α_k η_k)`` and ``y_k = $(_tex(:widehat, "y"))_k``
are appended at the end. This process ensures that new information about the objective
function is always included and the old, probably no longer relevant, information is discarded.

# Provided functors

* `(mp::AbstractManoptProblem, st::QuasiNewtonState) -> η` to compute the update direction
* `(η, mp::AbstractManoptProblem, st::QuasiNewtonState) -> η` to compute the update direction in-place of `η`

# Fields

* `memory_s`:                the set of the stored (and transported) search directions times step size `` $(_math(:Sequence, _tex(:widehat, "s"), "i", "k-m", "k-1"))``.
* `memory_y`:                set of the stored gradient differences ``$(_math(:Sequence, _tex(:widehat, "y"), "i", "k-m", "k-1"))``.
* `ξ`:                       a variable used in the two-loop recursion.
* `ρ`:                       a variable used in the two-loop recursion.
* `initial_scale`:           initial scaling of the Hessian, deactivate (e.g. when using a preconditioner) by passing `nothing`
$(_fields(:vector_transport_method))
* `message`:                 a string containing a potential warning that might have appeared
* `project!`:                a function to stabilize the update by projecting on the tangent space
* `nonpositive_curvature_behavior`: how non-positive-definite pairs (s, y) are detected and
  handled in vector transport. Allowed values are:
  * `:ignore` (default): pairs whose inner product is zero are omitted from the current Hessian
    approximation but are retained in memory for further iterations. This may lead to
    non-positive-definite Hessians and non-descent directions being selected and thus needs to be
    handled elsewhere.
  * `:byrd`: pairs such that `inner(M, p, X_s, Y_s) <= sy_tol * norm(M, p, Y_s)^2` are removed
    from memory (see [ByrdLuNocedalZhu:1995](@cite), Eq. (3.9) and its discussion).
* `sy_tol`:                  tolerance for detecting non-positive-definite pairs (X_s, Y_s).
                             The pairs may lose positive-definiteness after vector transport.

# Constructor

    QuasiNewtonLimitedMemoryDirectionUpdate(
        M::AbstractManifold,
        p,
        update::AbstractQuasiNewtonUpdateRule,
        memory_size::Int;
        initial_vector=zero_vector(M, p),
        initial_scale=1.0,
        project!=copyto!,
        vector_transport_method=default_vector_transport_method(M, typeof(p)),
        nonpositive_curvature_behavior::Symbol=:ignore,
        sy_tol::Real=1.0e-8,
    )

# See also

[`InverseBFGS`](@ref)
[`QuasiNewtonCautiousDirectionUpdate`](@ref)
[`AbstractQuasiNewtonDirectionUpdate`](@ref)
"""
mutable struct QuasiNewtonLimitedMemoryDirectionUpdate{
        NT <: AbstractQuasiNewtonUpdateRule,
        T,
        F,
        V <: AbstractVector{F},
        G <: Union{F, Nothing},
        VT <: AbstractVectorTransportMethod,
        Proj,
    } <: AbstractQuasiNewtonDirectionUpdate
    memory_s::CircularBuffer{T}
    memory_y::CircularBuffer{T}
    ξ::V
    ρ::V
    initial_scale::G
    project!::Proj
    vector_transport_method::VT
    nonpositive_curvature_behavior::Symbol
    sy_tol::F
    message::String
end
function QuasiNewtonLimitedMemoryDirectionUpdate(
        M::AbstractManifold, p, ::NT, memory_size::Int;
        initial_vector::T = zero_vector(M, p),
        initial_scale::G = 1.0,
        (project!)::Proj = (copyto!),
        vector_transport_method::VTM = default_vector_transport_method(M, typeof(p)),
        nonpositive_curvature_behavior::Symbol = :ignore,
        sy_tol::Real = 1.0e-8,
    ) where {
        NT <: AbstractQuasiNewtonUpdateRule,
        T,
        VTM <: AbstractVectorTransportMethod,
        Proj,
        G <: Union{<:Real, Nothing},
    }
    # `initial_scale` is converted to the number type of the point and the vector, so that its
    # default, a `Float64`, does not change the number type of the whole update
    mT = float(real(allocate_result_type(M, QuasiNewtonLimitedMemoryDirectionUpdate, (p, initial_vector))))
    m1 = zeros(mT, memory_size)
    m2 = zeros(mT, memory_size)
    _initial_state = !isnothing(initial_scale) ? convert(mT, initial_scale) : initial_scale
    return QuasiNewtonLimitedMemoryDirectionUpdate{
        NT, T, mT, typeof(m1), typeof(_initial_state), VTM, Proj,
    }(
        _memory_buffer(T, memory_size),
        _memory_buffer(T, memory_size),
        m1,
        m2,
        _initial_state,
        project!,
        vector_transport_method,
        nonpositive_curvature_behavior,
        sy_tol,
        "",
    )
end
# a `CircularBuffer` needs a positive capacity, so without memory a buffer is stored that stays empty
_memory_buffer(::Type{T}, memory_size::Int) where {T} = CircularBuffer{T}(max(memory_size, 1))
# the number of pairs that can be stored
_memory_size(d::QuasiNewtonLimitedMemoryDirectionUpdate) = length(d.ρ)
get_message(d::QuasiNewtonLimitedMemoryDirectionUpdate) = d.message
function status_summary(
        d::QuasiNewtonLimitedMemoryDirectionUpdate{T}; context::Symbol = :default
    ) where {T}
    (context === :short) && return repr(d)
    scale = isnothing(d.initial_scale) ? "deactivated" : "$(d.initial_scale)"
    (context === :inline) &&
        return "A limited memory $(T) direction update of memory size $(_memory_size(d))."
    return """
    A limited memory quasi Newton direction update

    ## Parameters
    * update rule:                    $(_MANOPT_INDENT)$(T)
    * memory size:                    $(_MANOPT_INDENT)$(_memory_size(d))
    * currently stored:               $(_MANOPT_INDENT)$(length(d.memory_s))
    * initial scaling:                $(_MANOPT_INDENT)$(scale)
    * projection:                     $(_MANOPT_INDENT)$(d.project! === copyto! ? "none" : "$(d.project!)")
    * nonpositive curvature behavior: $(_MANOPT_INDENT):$(d.nonpositive_curvature_behavior)
    * tolerance sy_tol:               $(_MANOPT_INDENT)$(d.sy_tol)
    * vector transport method:        $(_MANOPT_INDENT)$(d.vector_transport_method)
    """
end
function (d::QuasiNewtonLimitedMemoryDirectionUpdate{InverseBFGS})(
        mp::AbstractManoptProblem, st
    )
    r = zero_vector(get_manifold(mp), get_iterate(st))
    return d(r, mp, st)
end
function (d::QuasiNewtonLimitedMemoryDirectionUpdate{InverseBFGS})(
        r, mp::AbstractManoptProblem, st
    )
    M = get_manifold(mp)
    copyto!(M, r, get_iterate(st), get_gradient(st))
    return _apply_inverse_hessian!(d, r, mp, st)
end

# Overwrite `r` with `-H r`, where `H` is the inverse Hessian approximation stored in `d`,
# using the two-loop recursion. Used with the gradient `r` from the state, and with a
# modified gradient by `QuasiNewtonLimitedMemoryBoxDirectionUpdate`.
function _apply_inverse_hessian!(
        d::QuasiNewtonLimitedMemoryDirectionUpdate{InverseBFGS}, r, mp::AbstractManoptProblem, st
    )
    isempty(d.message) || (d.message = "") # reset message
    M = get_manifold(mp)
    p = get_iterate(st)
    m = length(d.memory_s)
    if m == 0
        st.preconditioner(r, mp, st)
        r .*= -1
        return r
    end
    # backward pass
    for i in m:-1:1
        # d.ρ is precomputed in the Hessian update
        d.ξ[i] = real(inner(M, p, d.memory_s[i], r)) * d.ρ[i]
        r .-= d.ξ[i] .* d.memory_y[i]
    end
    last_safe_index = -1
    for i in eachindex(d.ρ)
        if abs(d.ρ[i]) > 0
            last_safe_index = i
        end
    end
    if (last_safe_index == -1)
        d.message = "All memory pairs yield zero inner products, falling back to a gradient step."
        st.preconditioner(r, mp, st)
        r .*= -1
        return r
    end
    # initial scaling guess
    if !isnothing(d.initial_scale)
        r .*=
            d.initial_scale /
            (d.ρ[last_safe_index] * norm(M, p, d.memory_y[last_safe_index])^2)
    end
    # precon
    st.preconditioner(r, mp, st)
    #
    # forward pass
    for i in eachindex(d.ρ)
        if abs(d.ρ[i]) > 0
            coeff = d.ξ[i] - d.ρ[i] * real(inner(M, p, d.memory_y[i], r))
            r .+= coeff .* d.memory_s[i]
        end
    end
    # potentially stabilize step by projecting.
    d.project!(M, r, p, r)
    r .*= -1
    return r
end

"""
    initialize_update!(d::QuasiNewtonLimitedMemoryDirectionUpdate)

Initialize the limited memory direction update by emptying the memory buffers.
"""
function initialize_update!(d::QuasiNewtonLimitedMemoryDirectionUpdate)
    empty!(d.memory_s)
    empty!(d.memory_y)
    fill!(d.ρ, 0)
    fill!(d.ξ, 0)
    return d
end

function show(io::IO, qns::QuasiNewtonLimitedMemoryDirectionUpdate)
    return print(io, "QuasiNewtonLimitedMemoryDirectionUpdate with memory size $(_memory_size(qns)) and $(qns.vector_transport_method) as vector transport.")
end


#
#
# ---
@doc raw"""
    QuasiNewtonLimitedMemoryBoxDirectionUpdate <: AbstractQuasiNewtonDirectionUpdate

A limited memory quasi-Newton direction update with support for box constraints.

It stores an approximation of the Hessian of a scalar function in the compact form
``B_k = θ_k I - W_k M_k W_k^{\mathrm{T}}``,
where ``θ_k > 0`` is the current scaling factor stored in `current_scale`;
while the memory is empty, ``B_k = θ^{-1} I`` holds for the initial scaling guess ``θ > 0``.
Matrix ``M_k = \left(\begin{smallmatrix}M₁₁ & M₂₁^{\mathrm{T}}\\ M₂₁ & M₂₂\end{smallmatrix}\right)``
is stored using its blocks.
Blocks ``W_k`` are (implicitly) composed from `memory_y` and `memory_s` stored in `qn_du`
of type [`QuasiNewtonLimitedMemoryDirectionUpdate`](@ref).

Initial scale ``θ`` is the `initial_scale` of the wrapped update `qn_du`; if the memory is not empty,
the current scale is set to ``\frac{\|y_k\|^2}{⟨s_k, y_k⟩ θ}``, where ``k`` is the most recent
index for which ``⟨s_k, y_k⟩`` is not equal to 0.

`last_gcd_result` and `last_gcd_stepsize` store the status and the maximal step size returned
by the last generalized Cauchy direction search, see [`find_generalized_cauchy_direction!`](@ref).

# Sufficient decrease test

While the memory holds curvature pairs, the generalized Cauchy direction ``d`` computed from
the quasi-Newton direction is only returned if it decreases the quadratic model
``m(d) = ⟨X, d⟩ + \frac{1}{2}⟨d, B d⟩`` sufficiently, that is if
```math
-m(d) ≥ κ ψ,
```
where ``κ ≥ 0`` is the `model_decrease_factor` and ``ψ`` is computed by
[`model_decrease_reference`](@ref). This guards against projected quasi-Newton paths whose
model decrease is negligible although the point is far from stationary.
If the test fails, the zero vector is returned and `last_gcd_result` is set to
`:insufficient_decrease`. The direction is hence handled like a non-descent direction by
[`quasi_Newton`](@ref), which by default reinitializes this update and computes the
generalized Cauchy direction for the empty memory.
The number of failed tests since the construction of the update is stored in
`insufficient_decrease_count`.
With an empty memory, the direction is the generalized Cauchy direction along the projected
negative gradient, so no test is performed. Setting `model_decrease_factor` to 0 deactivates
the test.

# Constructor

    QuasiNewtonLimitedMemoryBoxDirectionUpdate(
        qn_du::QuasiNewtonLimitedMemoryDirectionUpdate; model_decrease_factor::Real=1e-4
    )

See [ByrdNocedalSchnabel:1994](@cite) for details on the compact representation.
"""
mutable struct QuasiNewtonLimitedMemoryBoxDirectionUpdate{
        TDU <: QuasiNewtonLimitedMemoryDirectionUpdate,
        F <: Real,
        T_HM <: AbstractMatrix,
        V <: AbstractVector,
    } <: AbstractQuasiNewtonDirectionUpdate
    # this approximates inverse Hessian
    qn_du::TDU

    # fields for approximating the Hessian
    current_scale::F
    M_11::T_HM
    M_21::T_HM
    M_22::T_HM
    # buffer for calculating W_k blocks
    buffer_inner_Sk_X::V
    buffer_inner_Sk_Y::V
    buffer_inner_Yk_X::V
    buffer_inner_Yk_Y::V
    last_gcd_result::Symbol
    last_gcd_stepsize::F
    model_decrease_factor::F
    insufficient_decrease_count::Int
end

# a deactivated `initial_scale` (`nothing`, used together with a preconditioner) acts as 1,
# the same convention as `update_hessian!` in src/solvers/quasi_Newton.jl
function _box_initial_scale(gh::QuasiNewtonLimitedMemoryBoxDirectionUpdate)
    return isnothing(gh.qn_du.initial_scale) ? one(gh.current_scale) : gh.qn_du.initial_scale
end

function status_summary(
        d::QuasiNewtonLimitedMemoryBoxDirectionUpdate; context::Symbol = :default
    )
    (context === :short) && return repr(d)
    (context === :inline) &&
        return "A limited memory direction update with support for box constraints; internally: $(status_summary(d.qn_du; context = :inline))"
    return """
    A limited memory quasi Newton direction update with support for box constraints

    ## Parameters
    * current scale:                $(_MANOPT_INDENT)$(d.current_scale)
    * last Cauchy direction result: $(_MANOPT_INDENT):$(d.last_gcd_result)
    * last Cauchy step size:        $(_MANOPT_INDENT)$(d.last_gcd_stepsize)
    * model decrease factor:        $(_MANOPT_INDENT)$(d.model_decrease_factor)
    * insufficient decrease count:  $(_MANOPT_INDENT)$(d.insufficient_decrease_count)

    ## Internal direction update
    $(_in_str(status_summary(d.qn_du; context = context); indent = 1, headers = 1))
    """
end

function get_parameter(d::QuasiNewtonLimitedMemoryBoxDirectionUpdate, ::Val{:max_stepsize})
    if d.last_gcd_result === :found_limited
        return d.last_gcd_stepsize
    else
        return Inf
    end
end

function QuasiNewtonLimitedMemoryBoxDirectionUpdate(
        qn_du::QuasiNewtonLimitedMemoryDirectionUpdate{<:AbstractQuasiNewtonUpdateRule, T, F};
        model_decrease_factor::Real = 1.0e-4,
    ) where {T, F <: Real}
    model_decrease_factor < 0 && throw(
        DomainError(model_decrease_factor, "The model decrease factor must be nonnegative.")
    )
    memory_size = _memory_size(qn_du)
    M_11 = zeros(F, memory_size, memory_size)
    M_21 = zeros(F, memory_size, memory_size)
    M_22 = zeros(F, memory_size, memory_size)
    buffer_inner_Sk_X = zeros(F, memory_size)
    buffer_inner_Sk_Y = zeros(F, memory_size)
    buffer_inner_Yk_X = zeros(F, memory_size)
    buffer_inner_Yk_Y = zeros(F, memory_size)
    return QuasiNewtonLimitedMemoryBoxDirectionUpdate{
        typeof(qn_du), F, typeof(M_11), typeof(buffer_inner_Sk_X),
    }(
        qn_du,
        isnothing(qn_du.initial_scale) ? one(F) : inv(convert(F, qn_du.initial_scale)),
        M_11,
        M_21,
        M_22,
        buffer_inner_Sk_X,
        buffer_inner_Sk_Y,
        buffer_inner_Yk_X,
        buffer_inner_Yk_Y,
        :not_searched,
        NaN,
        model_decrease_factor,
        0,
    )
end

function initialize_update!(ha::QuasiNewtonLimitedMemoryBoxDirectionUpdate)
    initialize_update!(ha.qn_du)
    # with an empty memory the Hessian approximation is `θ Id` with `θ = 1/initial_scale`
    ha.current_scale = inv(_box_initial_scale(ha))
    ha.last_gcd_result = :not_searched
    return ha
end

function (d::QuasiNewtonLimitedMemoryBoxDirectionUpdate)(
        mp::AbstractManoptProblem, st
    )
    r = zero_vector(get_manifold(mp), get_iterate(st))
    return d(r, mp, st)
end
function (d::QuasiNewtonLimitedMemoryBoxDirectionUpdate)(
        r, mp::AbstractManoptProblem, st
    )
    M = get_manifold(mp)
    p = get_iterate(st)
    X = get_gradient(st)
    # Restrict the quasi-Newton direction to the variables that are not held at their bounds
    # by the gradient. Otherwise the gradient elements of the held variables, which do not
    # vanish at stationary points, leak into the direction of the free variables through the
    # off-diagonal entries of the inverse Hessian approximation, and the held variables can
    # be moved into the box against their gradient. The tangent cone projection in the
    # generalized Cauchy direction search only removes elements that point out of the box.
    copyto!(M, r, p, X)
    zero_at_active_bounds!(M, r, p, X)
    _apply_inverse_hessian!(d.qn_du, r, mp, st)
    zero_at_active_bounds!(M, r, p, X)
    gcd = GeneralizedCauchyDirectionSubsolver(M, p, d)
    d.last_gcd_result, d.last_gcd_stepsize = find_generalized_cauchy_direction!(M, gcd, r, p, r, X)
    # With an empty memory, `r` is the generalized Cauchy direction along the projected
    # negative gradient and needs no test. `:not_found` already yields the zero vector.
    if d.model_decrease_factor > 0 && d.last_gcd_result !== :not_found &&
            any(!iszero, d.qn_du.ρ)
        model_decrease = -(real(inner(M, p, X, r)) + hessian_value_diag(d, M, p, r) / 2)
        # the projected direction of the search is no longer needed, use it as a buffer
        ψ = model_decrease_reference(d, M, p, X, gcd.d_projected)
        if model_decrease < d.model_decrease_factor * ψ
            zero_vector!(M, r, p)
            d.last_gcd_result = :insufficient_decrease
            d.last_gcd_stepsize = NaN
            d.insufficient_decrease_count += 1
        end
    end
    return r
end

@doc raw"""
    hessian_norm_bound(gh::QuasiNewtonLimitedMemoryBoxDirectionUpdate, M::AbstractManifold, p)

Return an upper bound ``\hat λ`` on the largest eigenvalue of the Hessian approximation
``B`` stored in `gh`,
```math
\hat λ = θ + \sum_{i} \frac{\lVert y_i \rVert^2}{⟨s_i, y_i⟩},
```
where ``θ`` is the current scale and the sum runs over the stored pairs with
``⟨s_i, y_i⟩ > 0``.
``B`` results from BFGS updates of ``θ \operatorname{Id}``, each of which subtracts a positive
semidefinite rank-one term and adds ``\frac{y_i y_i^{\mathrm{T}}}{⟨s_i, y_i⟩}``.
By Weyl's inequality, the largest eigenvalue increases by at most
``\frac{\lVert y_i\rVert^2}{⟨s_i, y_i⟩}`` per update.
"""
function hessian_norm_bound(gh::QuasiNewtonLimitedMemoryBoxDirectionUpdate, M::AbstractManifold, p)
    bound = gh.current_scale
    for i in 1:length(gh.qn_du.memory_y)
        ρ_i = gh.qn_du.ρ[i]
        (ρ_i > 0) || continue
        # written this way to avoid an overflow of the squared norm, cf. `update_current_scale!`
        y_norm = norm(M, p, gh.qn_du.memory_y[i])
        bound += (ρ_i * y_norm) * y_norm
    end
    return bound
end

"""
    isotropic_max_stepsize(M::AbstractManifold, p)

Return the smallest maximal step size [`max_stepsize`](@ref)`(N, q)` among the components
`N` of the product manifold `M`, at the corresponding components `q` of `p`, that do not
have an anisotropic maximal step size. Return `Inf` if there is no such component, and for
manifolds that are not product manifolds.
These are the limits that [`find_generalized_cauchy_direction!`](@ref) imposes on the
manifold components of the search direction.
"""
isotropic_max_stepsize(::AbstractManifold, ::Any) = Inf
function isotropic_max_stepsize(M::ProductManifold, p)
    t = Inf
    for (N, q) in zip(M.manifolds, submanifold_components(M, p))
        has_anisotropic_max_stepsize(N) || (t = min(t, max_stepsize(N, q)))
    end
    return t
end

@doc raw"""
    model_decrease_reference(gh::QuasiNewtonLimitedMemoryBoxDirectionUpdate, M::AbstractManifold, p, X, Y)

Compute the reference value ``ψ`` for the sufficient decrease test of the generalized
Cauchy direction in [`QuasiNewtonLimitedMemoryBoxDirectionUpdate`](@ref),
```math
ψ = \frac{h^2}{\lVert X \rVert} \min\Bigl\{\frac{h}{\max\{1, \hat λ\}},\ t_{\max}\Bigr\},
```
where ``X`` is the gradient at ``p``, ``h`` is the norm of the projected negative gradient
[`project_truncate`](@ref Manopt.project_truncate)`(M, p, -X)`,
``\hat λ`` is the bound from [`hessian_norm_bound`](@ref), and ``t_{\max}`` is the
[`isotropic_max_stepsize`](@ref).
`Y` is used as a buffer for the projected negative gradient. If ``h = 0``, ``ψ = 0``.

The value mimics the lower bound on the model decrease achieved by the generalized Cauchy
point along the projected negative gradient from [ConnGouldToint:1988; Lemma 5](@cite).
There, the bounds on the norm of the gradient and of the Hessian approximation are replaced
by ``\lVert X \rVert`` and ``\hat λ``.
If the quasi-Newton step ``-B^{-1}X`` is feasible and does not exceed the maximal step size,
it is the generalized Cauchy direction, and its model decrease
``\frac{1}{2}⟨X, B^{-1}X⟩ ≥ \frac{\lVert X \rVert^2}{2\hat λ}`` is at least ``ψ/2``.
"""
function model_decrease_reference(
        gh::QuasiNewtonLimitedMemoryBoxDirectionUpdate, M::AbstractManifold, p, X, Y
    )
    copyto!(M, Y, p, X)
    Y .*= -1
    project_truncate!(M, Y, p, Y)
    h = norm(M, p, Y)
    iszero(h) && return zero(h)
    λ = hessian_norm_bound(gh, M, p)
    return h^2 / norm(M, p, X) * min(h / max(one(λ), λ), isotropic_max_stepsize(M, p))
end

get_update_vector_transport(u::QuasiNewtonLimitedMemoryBoxDirectionUpdate) = get_update_vector_transport(u.qn_du)
get_message(d::QuasiNewtonLimitedMemoryBoxDirectionUpdate) = get_message(d.qn_du)

@doc """
    QuasiNewtonCautiousDirectionUpdate <: AbstractQuasiNewtonDirectionUpdate

These [`AbstractQuasiNewtonDirectionUpdate`](@ref)s represent any quasi-Newton update rule,
which are based on the idea of a so-called cautious update. The search direction is calculated
as given in [`QuasiNewtonMatrixDirectionUpdate`](@ref), [`QuasiNewtonLimitedMemoryDirectionUpdate`](@ref)
or [`QuasiNewtonLimitedMemoryBoxDirectionUpdate`](@ref), but the update then is only executed if

```math
$(_tex(:frac, "g_{p_{k+1}}(y_k,s_k)", "$(_tex(:norm, "s_k"; index = "p_{k+1}"))^{2}")) ≥ θ(h_k),
```

is satisfied, where ``θ`` is a monotone increasing function satisfying ``θ(0) = 0``
and ``θ`` is strictly increasing at ``0``.
Here ``h_k`` is the norm of the projected negative gradient
[`project_truncate`](@ref Manopt.project_truncate)`(M, p_k, -X_k)` for the gradient ``X_k``
at ``p_k``, as measured by [`StopWhenProjectedNegativeGradientNormLess`](@ref).
On manifolds without box constraints, ``h_k = $(_tex(:norm, "$(_tex(:grad))f(p_k)"; index = "p_k"))``,
which is the rule of [HuangAbsilGallivan:2018](@cite).
With box constraints, the norm of the gradient does not vanish at stationary points with
active bounds, so ``h_k`` is used instead. If this is not the case, the corresponding
update is skipped, which means that for [`QuasiNewtonMatrixDirectionUpdate`](@ref)
the matrix ``H_k`` or ``B_k`` is not updated.
The basis ``$(_math(:Sequence, "b", "i", "1", "n"))`` is nevertheless transported into the upcoming tangent
space ``T_{p_{k+1}} $(_math(:Manifold))``, and for [`QuasiNewtonLimitedMemoryDirectionUpdate`](@ref)
neither the oldest vector pair ``$(_tex(:widetilde, "s"))_{k-m}``, ``$(_tex(:widetilde, "y"))_{k-m}`` is
discarded nor the newest vector pair ``$(_tex(:widetilde, "s"))_k, $(_tex(:widetilde, "y"))_k`` is added
into storage, but all stored vector pairs ``$(_tex(:set, "$(_tex(:widetilde, "s"))_i, $(_tex(:widetilde, "y"))_i"))_{i=k-m}^{k-1}``
are transported into the tangent space ``T_{p_{k+1}} $(_math(:Manifold))``.
For [`QuasiNewtonLimitedMemoryBoxDirectionUpdate`](@ref) the stored vector pairs of its
internal limited memory update are treated the same way, and the compact representation of the
Hessian approximation is recomputed from the transported pairs in either case.
For the limited memory updates, the newest pair is only added if it also satisfies the curvature
condition of the wrapped update, see `nonpositive_curvature_behavior` in
[`QuasiNewtonLimitedMemoryDirectionUpdate`](@ref).
Whether it is added or not, every stored pair is removed if, after its transport into
``T_{p_{k+1}} $(_math(:Manifold))``, it violates the curvature condition or, if `retest` is
`true`, the decision rule with the same bound ``θ(h_k)``.
A vector transport that is not isometric changes inner products and norms, so without this
test the memory could contain pairs that violate the decision rule.
The [`ParallelTransport`](@extref `ManifoldsBase.ParallelTransport`) is isometric: the stored
pairs keep the ratio ``g(y_i,s_i)/$(_tex(:norm, "s_i"))^2`` with which they were stored,
so the test is off by default for it.
The maximal step size reported by the generalized Cauchy direction search of the wrapped update,
see [`get_parameter`](@ref), is passed on.
If [`InverseBFGS`](@ref) is chosen as update — either within a [`QuasiNewtonMatrixDirectionUpdate`](@ref)
or a [`QuasiNewtonLimitedMemoryDirectionUpdate`](@ref) — then the resulting
method follows the method of [HuangAbsilGallivan:2018](@cite),
taking into account that the corresponding step size is chosen.

# Provided functors

* `(mp::AbstractManoptProblem, st::QuasiNewtonState) -> η` to compute the update direction
* `(η, mp::AbstractManoptProblem, st::QuasiNewtonState) -> η` to compute the update direction in-place of `η`

# Fields

* `update`: an [`AbstractQuasiNewtonDirectionUpdate`](@ref)
* `θ`:      a monotone increasing function satisfying ``θ(0) = 0`` and ``θ`` is strictly increasing at ``0``.
* `projected_gradient_norm`: the norm ``h_k`` of the projected negative gradient at the
  point where the direction was last computed, used in the decision rule of the next update,
  so that the gradient is not evaluated again. Its type is the real floating point type of
  the numbers stored in `update`. It is `NaN` if no direction was computed since
  the last update; then the update evaluates the gradient at ``p_k``.
* `retest`: whether the stored pairs of a limited memory update are tested against the
  decision rule after each transport. It is not used by [`QuasiNewtonMatrixDirectionUpdate`](@ref).

# Constructor

    QuasiNewtonCautiousDirectionUpdate(U::QuasiNewtonMatrixDirectionUpdate; kwargs...)
    QuasiNewtonCautiousDirectionUpdate(U::QuasiNewtonLimitedMemoryDirectionUpdate; kwargs...)
    QuasiNewtonCautiousDirectionUpdate(U::QuasiNewtonLimitedMemoryBoxDirectionUpdate; kwargs...)

Generate a cautious update for a matrix based, a limited memory based, or a limited memory
based update rule with support for box constraints.

## Keyword arguments

* `θ = identity`: the function in the decision rule.
* `retest::Bool`: whether to test the stored pairs after each transport. The default is
  `false` if the vector transport of `U` is the
  [`ParallelTransport`](@extref `ManifoldsBase.ParallelTransport`), on product manifolds
  in every component of a `ProductVectorTransport`, and `true` otherwise.

# See also

[`QuasiNewtonMatrixDirectionUpdate`](@ref)
[`QuasiNewtonLimitedMemoryDirectionUpdate`](@ref)
[`QuasiNewtonLimitedMemoryBoxDirectionUpdate`](@ref)
"""
mutable struct QuasiNewtonCautiousDirectionUpdate{
        U <: Union{
            QuasiNewtonMatrixDirectionUpdate,
            QuasiNewtonLimitedMemoryDirectionUpdate,
            QuasiNewtonLimitedMemoryBoxDirectionUpdate,
        },
        Tθ,
        R <: Real,
    } <: AbstractQuasiNewtonDirectionUpdate
    update::U
    θ::Tθ
    projected_gradient_norm::R
    retest::Bool
end
function QuasiNewtonCautiousDirectionUpdate(
        update::U; θ::Function = identity,
        retest::Bool = !_is_parallel_transport(get_update_vector_transport(update)),
    ) where {
        U <: Union{
            QuasiNewtonMatrixDirectionUpdate,
            QuasiNewtonLimitedMemoryDirectionUpdate,
            QuasiNewtonLimitedMemoryBoxDirectionUpdate,
        },
    }
    R = _real_number_type(update)
    return QuasiNewtonCautiousDirectionUpdate{U, typeof(θ), R}(update, θ, R(NaN), retest)
end

# the real floating point type of the numbers stored in a direction update
_real_number_type(d::QuasiNewtonMatrixDirectionUpdate) = real(float(eltype(d.matrix)))
function _real_number_type(
        ::QuasiNewtonLimitedMemoryDirectionUpdate{<:AbstractQuasiNewtonUpdateRule, T, F}
    ) where {T, F}
    return real(float(F))
end
_real_number_type(d::QuasiNewtonLimitedMemoryBoxDirectionUpdate) = _real_number_type(d.qn_du)
function status_summary(d::QuasiNewtonCautiousDirectionUpdate; context::Symbol = :default)
    (context === :short) && return repr(d)
    (context === :inline) &&
        return "A cautious direction update with θ = $(d.θ); internally: $(status_summary(d.update; context = :inline))"
    return """
    A cautious quasi Newton direction update

    ## Parameters
    * θ:      $(_MANOPT_INDENT)$(d.θ)
    * retest: $(_MANOPT_INDENT)$(d.retest)

    ## Internal direction update
    $(_in_str(status_summary(d.update; context = context); indent = 1, headers = 1))
    """
end
function show(io::IO, d::QuasiNewtonCautiousDirectionUpdate)
    print(io, "QuasiNewtonCautiousDirectionUpdate with θ = $(d.θ) and internal state:\n")
    return print(io, d.update)
end
# the norm of the projected negative gradient `project_truncate(M, p, -X)` for the gradient `X`
# at `p`; on manifolds without box constraints it is the norm of `X`, computed without allocating
function _projected_gradient_norm(M::AbstractManifold, p, X)
    has_anisotropic_max_stepsize(M) || return norm(M, p, X)
    Y = copy(M, p, X)
    Y .*= -1
    project_truncate!(M, Y, p, Y)
    return norm(M, p, Y)
end
# record the projected gradient norm at the current iterate for the decision rule of the next update
function _record_projected_gradient_norm!(d::QuasiNewtonCautiousDirectionUpdate, mp::AbstractManoptProblem, st)
    d.projected_gradient_norm = _projected_gradient_norm(get_manifold(mp), get_iterate(st), get_gradient(st))
    return d
end
function (d::QuasiNewtonCautiousDirectionUpdate)(mp::AbstractManoptProblem, st)
    _record_projected_gradient_norm!(d, mp, st)
    return d.update(mp, st)
end
function (d::QuasiNewtonCautiousDirectionUpdate)(r, mp::AbstractManoptProblem, st)
    _record_projected_gradient_norm!(d, mp, st)
    return d.update(r, mp, st)
end

# access the inner vector transport method
function get_update_vector_transport(u::AbstractQuasiNewtonDirectionUpdate)
    return u.vector_transport_method
end
function get_update_vector_transport(u::QuasiNewtonCautiousDirectionUpdate)
    return get_update_vector_transport(u.update)
end
get_message(d::QuasiNewtonCautiousDirectionUpdate) = get_message(d.update)
function get_parameter(d::QuasiNewtonCautiousDirectionUpdate, v::Val{:max_stepsize})
    return get_parameter(d.update, v)
end
function initialize_update!(d::QuasiNewtonCautiousDirectionUpdate)
    initialize_update!(d.update)
    d.projected_gradient_norm = NaN
    return d
end

function get_at_bound_index(M::ProductManifold, X, b::Tuple{Int, Any})
    return get_at_bound_index(M.manifolds[b[1]], submanifold_component(M, X, b[1]), b[2])
end

@doc raw"""
    hessian_value_diag(gh::QuasiNewtonLimitedMemoryBoxDirectionUpdate, M::AbstractManifold, p, X)

Compute ``⟨X, B X⟩``, where ``B`` is the (1, 1)-Hessian represented by `gh`.
"""
function hessian_value_diag(gh::QuasiNewtonLimitedMemoryBoxDirectionUpdate, M::AbstractManifold, p, X)
    m = length(gh.qn_du.memory_s)
    num_nonzero_rho = count(!iszero, gh.qn_du.ρ)

    normX_sqr = norm(M, p, X)^2

    if m == 0 || num_nonzero_rho == 0
        return _box_initial_scale(gh) \ normX_sqr
    end

    ii = 1
    for i in 1:m
        iszero(gh.qn_du.ρ[i]) && continue
        gh.buffer_inner_Yk_X[ii] = inner(M, p, gh.qn_du.memory_y[i], X)
        gh.buffer_inner_Sk_X[ii] = gh.current_scale * inner(M, p, gh.qn_du.memory_s[i], X)

        ii += 1
    end
    buffer_inner_Yk = view(gh.buffer_inner_Yk_X, 1:num_nonzero_rho)
    buffer_inner_Sk = view(gh.buffer_inner_Sk_X, 1:num_nonzero_rho)

    return hessian_value_from_inner_products(gh, normX_sqr, buffer_inner_Yk, buffer_inner_Sk, buffer_inner_Yk, buffer_inner_Sk)
end

@doc raw"""
    hessian_value_diag(gh::QuasiNewtonLimitedMemoryBoxDirectionUpdate, M::AbstractManifold, p, X::UnitVector)

Compute ``⟨X, B X⟩``, where ``B`` is the (1, 1)-Hessian represented by `gh`, and `X` is the
[`UnitVector`](@ref).
"""
function hessian_value_diag(gh::QuasiNewtonLimitedMemoryBoxDirectionUpdate, M::AbstractManifold, p, X::UnitVector)
    b = X.index
    m = length(gh.qn_du.memory_s)
    num_nonzero_rho = count(!iszero, gh.qn_du.ρ)

    if m == 0 || num_nonzero_rho == 0
        return inv(_box_initial_scale(gh))
    end

    ii = 1
    for i in 1:m
        iszero(gh.qn_du.ρ[i]) && continue
        gh.buffer_inner_Yk_X[ii] = get_at_bound_index(M, gh.qn_du.memory_y[i], b)
        gh.buffer_inner_Sk_X[ii] = gh.current_scale * get_at_bound_index(M, gh.qn_du.memory_s[i], b)

        ii += 1
    end
    buffer_inner_Yk = view(gh.buffer_inner_Yk_X, 1:num_nonzero_rho)
    buffer_inner_Sk = view(gh.buffer_inner_Sk_X, 1:num_nonzero_rho)

    return hessian_value_from_inner_products(gh, one(eltype(gh.qn_du.ρ)), buffer_inner_Yk, buffer_inner_Sk, buffer_inner_Yk, buffer_inner_Sk)
end

@doc raw"""
    hessian_value(gh::QuasiNewtonLimitedMemoryBoxDirectionUpdate, M::AbstractManifold, p, X::UnitVector, Y)

Compute ``⟨X, B Y⟩``, where ``B`` is the (1, 1)-Hessian represented by `gh`, where `X` is the
[`UnitVector`](@ref).
"""
function hessian_value(gh::QuasiNewtonLimitedMemoryBoxDirectionUpdate, M::AbstractManifold, p, X::UnitVector, Y)
    b = X.index

    m = length(gh.qn_du.memory_s)
    num_nonzero_rho = count(!iszero, gh.qn_du.ρ)

    Yb = get_at_bound_index(M, Y, b)
    if m == 0 || num_nonzero_rho == 0
        return _box_initial_scale(gh) \ Yb
    end

    ii = 1
    for i in 1:m
        iszero(gh.qn_du.ρ[i]) && continue
        gh.buffer_inner_Yk_X[ii] = get_at_bound_index(M, gh.qn_du.memory_y[i], b)
        gh.buffer_inner_Sk_X[ii] = gh.current_scale * get_at_bound_index(M, gh.qn_du.memory_s[i], b)

        gh.buffer_inner_Yk_Y[ii] = inner(M, p, gh.qn_du.memory_y[i], Y)
        gh.buffer_inner_Sk_Y[ii] = gh.current_scale * inner(M, p, gh.qn_du.memory_s[i], Y)
        ii += 1
    end
    buffer_inner_Yk_X = view(gh.buffer_inner_Yk_X, 1:num_nonzero_rho)
    buffer_inner_Yk_Y = view(gh.buffer_inner_Yk_Y, 1:num_nonzero_rho)
    buffer_inner_Sk_X = view(gh.buffer_inner_Sk_X, 1:num_nonzero_rho)
    buffer_inner_Sk_Y = view(gh.buffer_inner_Sk_Y, 1:num_nonzero_rho)

    return hessian_value_from_inner_products(gh, Yb, buffer_inner_Yk_X, buffer_inner_Sk_X, buffer_inner_Yk_Y, buffer_inner_Sk_Y)
end

@doc raw"""
    update_current_scale!(M::AbstractManifold, p, gh::QuasiNewtonLimitedMemoryBoxDirectionUpdate)

Refresh the scaling factor and blockwise Hessian approximation stored in `gh` using the
nonzero curvature pairs currently in memory.

- Identifies the most recent index with nonzero ``ρ_i`` to scale the initial Hessian guess
    by ``ρ_i‖y_i‖^2 / θ``.
- Builds ``L_k`` and ``S_k^\top S_k`` from the stored ``(s_i, y_i)`` pairs and updates the
    block matrices ``M₁₁``, ``M₂₁``, and ``M₂₂`` via the blockwise inverse formula.
- If all ``ρ_i`` vanish, resets `current_scale` to the inverse of `initial_scale` and
    clears the block matrices.

Returns the mutated `gh`.
"""
function update_current_scale!(M::AbstractManifold, p, gh::QuasiNewtonLimitedMemoryBoxDirectionUpdate)
    m = length(gh.qn_du.memory_s)
    last_safe_index = -1
    for i in eachindex(gh.qn_du.ρ)
        if abs(gh.qn_du.ρ[i]) > 0
            last_safe_index = i
        end
    end

    if (last_safe_index == -1)
        # All memory yield zero inner products
        gh.current_scale = inv(_box_initial_scale(gh))
        gh.M_11 = zeros(eltype(gh.M_11), 0, 0)
        gh.M_21 = zeros(eltype(gh.M_21), 0, 0)
        gh.M_22 = zeros(eltype(gh.M_22), 0, 0)
        return gh
    end

    invA = Diagonal([-ri for ri in gh.qn_du.ρ if !iszero(ri)])
    num_nonzero_rho = count(!iszero, gh.qn_du.ρ)

    # the matrix inverted below can be ill-conditioned, so it is computed at least in `Float64`
    T = promote_type(Float64, eltype(gh.M_22))
    Lk = LowerTriangular(zeros(T, num_nonzero_rho, num_nonzero_rho))

    # total scaling factor for the initial Hessian
    # written this way to avoid floating point overflow (when ynorm is finite but ynorm^2 is Inf)
    # see CUTEst EXPQUAD problem for an example
    ynorm = norm(M, p, gh.qn_du.memory_y[last_safe_index])
    gh.current_scale = ((gh.qn_du.ρ[last_safe_index] * ynorm) * ynorm) / _box_initial_scale(gh)

    tsksk = Symmetric(zeros(T, num_nonzero_rho, num_nonzero_rho))
    ii = 1
    # fill Dk and Lk
    for i in 1:m
        iszero(gh.qn_du.ρ[i]) && continue
        jj = 1
        for j in 1:m
            iszero(gh.qn_du.ρ[j]) && continue
            if jj < ii
                Lk[ii, jj] = inner(M, p, gh.qn_du.memory_s[i], gh.qn_du.memory_y[j])
            end
            if ii <= jj
                tsksk.data[ii, jj] = inner(M, p, gh.qn_du.memory_s[i], gh.qn_du.memory_s[j])
            end
            jj += 1
        end
        ii += 1
    end
    tsksk.data .*= gh.current_scale

    # matrix inversion using the blockwise formula for speed
    # Schur complement of -Dk is the only non-diagonal matrix we actually need to inverse in this step
    W1 = Lk * invA
    W2 = W1 * Lk'
    gh.M_22 = inv(Symmetric(tsksk - W2))
    W3 = gh.M_22 * W1
    W4 = W1' * W3

    gh.M_11 = invA + W4
    gh.M_21 = -W3

    return gh
end

@doc raw"""
    hessian_value_from_inner_products(gh::QuasiNewtonLimitedMemoryBoxDirectionUpdate, iss::Real, cy1, cs1, cy2, cs2)

Evaluate the quadratic form defined by the current blockwise Hessian approximation stored in
`gh`, given precomputed coordinate vectors.

Arguments:
- `iss`: inner product of original vectors.
- `cy1`, `cy2`: coordinates of ``y``-like vectors in the ``Y_k`` basis.
- `cs1`, `cs2`: coordinates of ``s``-like vectors in the scaled ``S_k`` basis.

The result is ``θ·iss - cy₁ᵀ M₁₁ cy₂ - cs₁ᵀ M₂₁ cy₂ - cs₂ᵀ M₂₁ cy₁ - cs₁ᵀ M₂₂ cs₂`` using the blocks
``M₁₁``, ``M₂₁``, ``M₂₂`` stored in `gh` and the current scale ``θ``. Returns the scalar value.
"""
function hessian_value_from_inner_products(gh::QuasiNewtonLimitedMemoryBoxDirectionUpdate, iss::Real, cy1, cs1, cy2, cs2)
    result = gh.current_scale * iss
    if length(cy1) == 0
        return result
    end
    result -= dot(cy1, gh.M_11, cy2)
    result -= dot(cs1, gh.M_21, cy2) + dot(cs2, gh.M_21, cy1)
    result -= dot(cs1, gh.M_22, cs2)

    return result
end


@doc raw"""
    update_hessian!(gh::QuasiNewtonLimitedMemoryBoxDirectionUpdate, mp, st, p_old, k)

Update the Hessian approximation `gh` by moving it from the previous point `p_old` to the current iterate
and updating the stored `s` and `y` vectors, respectively.
"""
function update_hessian!(
        gh::QuasiNewtonLimitedMemoryBoxDirectionUpdate,
        mp::AbstractManoptProblem,
        st::AbstractManoptSolverState,
        p_old,
        k::Int;
        kwargs...,
    )
    (_memory_size(gh.qn_du) == 0) && return gh
    update_hessian!(gh.qn_du, mp, st, p_old, k; kwargs...)
    update_current_scale!(get_manifold(mp), get_iterate(st), gh)
    return gh
end


"""
    abstract type AbstractSegmentHessianUpdater end

Abstract type for methods that calculate f' and f'' in the GCD calculation in subsequent
line segments in [`GeneralizedCauchyDirectionSubsolver`](@ref).
"""
abstract type AbstractSegmentHessianUpdater end

"""
    init_updater!(::AbstractManifold, hessian_segment_updater::AbstractSegmentHessianUpdater, p, d, ha)

Method for initialization of `AbstractSegmentHessianUpdater` `hessian_segment_updater` just before the loop
that examines subsequent intervals for GCD.
"""
init_updater!(::AbstractManifold, hessian_segment_updater::AbstractSegmentHessianUpdater, p, d, ha)

"""
    GenericSegmentHessianUpdater{TX} <: AbstractSegmentHessianUpdater

Generic f' and f'' calculation that only relies on `hessian_value` but is relatively slow for
high-dimensional domains.

# Fields

* `d_z::TX`: the accumulated direction of the segments walked so far
* `d_tmp::TX`: the current direction, with the components that reached a bound set to zero
"""
struct GenericSegmentHessianUpdater{TX} <: AbstractSegmentHessianUpdater
    d_z::TX
    d_tmp::TX
end

function get_default_hessian_segment_updater(M::AbstractManifold, p, ::Any)
    return GenericSegmentHessianUpdater(zero_vector(M, p), zero_vector(M, p))
end

function init_updater!(M::AbstractManifold, hessian_segment_updater::GenericSegmentHessianUpdater, p, d, ha)
    zero_vector!(M, hessian_segment_updater.d_z, p)
    copyto!(M, hessian_segment_updater.d_tmp, d)
    return hessian_segment_updater
end

@doc raw"""
    (upd::GenericSegmentHessianUpdater)(M::AbstractManifold, p, t::Real, dt::Real, b, db, ha)

Calculate Hessian values ``⟨e_b, B d_z⟩`` and ``⟨e_b, B d_tmp⟩`` for the generalized Cauchy
point line search using the generic approach via `hessian_value` with [`UnitVector`](@ref).
``d_z`` starts with 0 and is updated in-place by adding `dt * d` to it.
"""
function (upd::GenericSegmentHessianUpdater)(M::AbstractManifold, p, t::Real, dt::Real, b, db, ha)
    upd.d_z .+= dt .* upd.d_tmp
    hv_eb_dz = hessian_value(ha, M, p, UnitVector(b), upd.d_z)
    hv_eb_d = hessian_value(ha, M, p, UnitVector(b), upd.d_tmp)

    set_zero_at_index!(M, upd.d_tmp, b)

    return hv_eb_dz, hv_eb_d
end

"""
    LimitedMemorySegmentHessianUpdater{TV <: AbstractVector} <: AbstractSegmentHessianUpdater

Hessian value calculation for generalized Cauchy direction line segments that is optimized for
[`QuasiNewtonLimitedMemoryBoxDirectionUpdate`](@ref). It relies on a specific Hessian structure.

# Fields

* `p_s::TV`: the inner products of the stored ``s_k`` with the current direction
* `p_y::TV`: the inner products of the stored ``y_k`` with the current direction
* `c_s::TV`: the inner products of the stored ``s_k`` with the accumulated direction ``d_z``
* `c_y::TV`: the inner products of the stored ``y_k`` with the accumulated direction ``d_z``
"""
struct LimitedMemorySegmentHessianUpdater{TV <: AbstractVector} <: AbstractSegmentHessianUpdater
    p_s::TV
    p_y::TV
    c_s::TV
    c_y::TV
end

function get_default_hessian_segment_updater(::AbstractManifold, p, ha::QuasiNewtonLimitedMemoryBoxDirectionUpdate)
    return LimitedMemorySegmentHessianUpdater(similar(ha.qn_du.ρ), similar(ha.qn_du.ρ), similar(ha.qn_du.ρ), similar(ha.qn_du.ρ))
end

function init_updater!(M::AbstractManifold, hessian_segment_updater::LimitedMemorySegmentHessianUpdater, p, d, ha::QuasiNewtonLimitedMemoryBoxDirectionUpdate)
    fill!(hessian_segment_updater.c_s, 0)
    fill!(hessian_segment_updater.c_y, 0)
    ii = 1
    for i in eachindex(ha.qn_du.ρ)
        if iszero(ha.qn_du.ρ[i])
            continue
        end

        hessian_segment_updater.p_s[ii] = ha.current_scale * inner(M, p, ha.qn_du.memory_s[i], d)
        hessian_segment_updater.p_y[ii] = inner(M, p, ha.qn_du.memory_y[i], d)
        ii += 1
    end
    return hessian_segment_updater
end

@doc raw"""
    (hessian_segment_updater::LimitedMemorySegmentHessianUpdater)(
        M::AbstractManifold, p,
        t::Real, dt::Real, b, db, ha::QuasiNewtonLimitedMemoryBoxDirectionUpdate
    )

Calculate Hessian values ``⟨e_b, B d_z⟩`` and ``⟨e_b, B d⟩`` for the generalized Cauchy
point line search using the limited-memory block Hessian stored in `ha`.
``d_z`` starts with 0 and is updated in-place by adding `dt * d` to it.

## Arguments:

- `M`: manifold.
- `p`: current iterate.
- `t`: current step length from `p`.
- `dt`: step length increment from the last step.
- `b`: bound index of the current segment.
- `db`: search direction component at the bound index `b`.

The updater reuses cached coordinate projections in `hessian_segment_updater` to cheaply
evaluate Hessian quadratic forms via `hessian_value_from_inner_products`.
"""
function (hessian_segment_updater::LimitedMemorySegmentHessianUpdater)(
        M::AbstractManifold, p,
        t::Real, dt::Real, b, db, ha::QuasiNewtonLimitedMemoryBoxDirectionUpdate
    )

    m = length(ha.qn_du.memory_s)
    num_nonzero_rho = count(!iszero, ha.qn_du.ρ)

    ii = 1
    for i in 1:m
        iszero(ha.qn_du.ρ[i]) && continue
        # setting _X to w_b from the paper
        ha.buffer_inner_Yk_X[ii] = get_at_bound_index(M, ha.qn_du.memory_y[i], b)
        ha.buffer_inner_Sk_X[ii] = ha.current_scale * get_at_bound_index(M, ha.qn_du.memory_s[i], b)

        ii += 1
    end

    buffer_inner_Yk_eb = view(ha.buffer_inner_Yk_X, 1:num_nonzero_rho)
    buffer_inner_Sk_eb = view(ha.buffer_inner_Sk_X, 1:num_nonzero_rho)

    buffer_inner_cy = view(hessian_segment_updater.c_y, 1:num_nonzero_rho)
    buffer_inner_cs = view(hessian_segment_updater.c_s, 1:num_nonzero_rho)
    buffer_inner_py = view(hessian_segment_updater.p_y, 1:num_nonzero_rho)
    buffer_inner_ps = view(hessian_segment_updater.p_s, 1:num_nonzero_rho)

    buffer_inner_cy .+= dt .* buffer_inner_py
    buffer_inner_cs .+= dt .* buffer_inner_ps

    eb_B_z = hessian_value_from_inner_products(ha, t * db, buffer_inner_Yk_eb, buffer_inner_Sk_eb, buffer_inner_cy, buffer_inner_cs)

    eb_B_d = hessian_value_from_inner_products(ha, db, buffer_inner_Yk_eb, buffer_inner_Sk_eb, buffer_inner_py, buffer_inner_ps)

    buffer_inner_py .-= db .* buffer_inner_Yk_eb
    buffer_inner_ps .-= db .* buffer_inner_Sk_eb

    return eb_B_z, eb_B_d
end

struct ProductIndex{T <: Tuple}
    ranges::T
end

Base.iterate(itr::ProductIndex) = _iterate(itr.ranges, 1, nothing)
Base.iterate(itr::ProductIndex, state) = _iterate(itr.ranges, state...)

function _iterate(ranges, i, st)
    i > length(ranges) && return nothing
    if st === nothing
        it = iterate(ranges[i])
        it === nothing && return _iterate(ranges, i + 1, nothing)
        (j, st2) = it
        return ((i, j), (i, st2))
    else
        it = iterate(ranges[i], st)
        if it === nothing
            return _iterate(ranges, i + 1, nothing)
        else
            (j, st2) = it
            return ((i, j), (i, st2))
        end
    end
end

"""
    to_coordinate_index(M::AbstractManifold, b::UnitVector{Int}, B::AbstractBasis)

Get the index of coordinate equal to 1 of [`UnitVector`](@ref) `b` with respect to
`AbstractBasis` `B`.
"""
to_coordinate_index(::AbstractManifold, b::UnitVector{Int}, ::AbstractBasis) = b.index
"""
    to_coordinate_index(M::ProductManifold, b::UnitVector{Tuple{Int, Int}}, B::AbstractBasis)

Get the index of coordinate equal to 1 of [`UnitVector`](@ref) `b` with respect to
`AbstractBasis` `B`.
"""
function to_coordinate_index(M::ProductManifold, b::UnitVector{Tuple{Int, Int}}, B::AbstractBasis)
    i, j = b.index
    offset = sum(k -> number_of_coordinates(M.manifolds[k], B), 1:(i - 1); init = 0)
    return offset + j
end

Base.length(itr::ProductIndex) = sum(length, itr.ranges)


"""
    get_bounds_index(::AbstractManifold)

Get the bound indices of manifold `M`. Standard manifolds don't have bounds, so
`Base.OneTo(0)`, that is an empty range, is returned.
"""
get_bounds_index(M::AbstractManifold) = Base.OneTo(0)
function get_bounds_index(M::ProductManifold)
    ranges = map(get_bounds_index, M.manifolds)
    iter = ProductIndex(ranges)
    return iter
end

"""
    get_stepsize_bound(M::AbstractManifold, p, d, i)

Get the upper bound on moving in direction `d` from point `p` on manifold `M`, for the
bound index `i`.
"""
get_stepsize_bound(M::AbstractManifold, p, d, i)
function get_stepsize_bound(M::ProductManifold, p, d, i::Tuple{Int, Any})
    i1, i2 = i
    return get_stepsize_bound(M.manifolds[i1], submanifold_component(M, p, i1), submanifold_component(M, d, i1), i2)
end

"""
    set_zero_at_index!(M::ProductManifold, d, i::Tuple{Int,Any})

Set the element of the `i[1]`th component of `d` at bound index `i[2]` to zero.
"""
function set_zero_at_index!(M::ProductManifold, d, i::Tuple{Int, Any})
    i1, i2 = i
    set_zero_at_index!(M.manifolds[i1], submanifold_component(M, d, i1), i2)
    return d
end

@doc raw"""
    zero_at_active_bounds!(M::AbstractManifold, Y, p, X)

Set the elements of the tangent vector `Y` at `p` to zero that belong to variables held at
their bounds according to the gradient `X` at `p`, that is variables at a lower bound with
a positive element of `X` or at an upper bound with a negative element of `X`. The negative
gradient points out of the box for these variables. Variables with equal lower and upper
bounds are hence always held, unless their element of `X` vanishes.
`Y` may alias `X`.

By default `Y` is not modified, since most manifolds don't have box constraints.
"""
zero_at_active_bounds!(::AbstractManifold, Y, p, X) = Y
function zero_at_active_bounds!(M::ProductManifold, Y, p, X)
    map(
        zero_at_active_bounds!,
        M.manifolds,
        submanifold_components(M, Y),
        submanifold_components(M, p),
        submanifold_components(M, X),
    )
    return Y
end

"""
    set_stepsize_bound!(M::AbstractManifold, d_out, p, d, t_current::Real)

Limit the per-component stepsize in `d_out` to the bound imposed by the box constraints.

For each component at index `i` in the tangent vector `d_out`, if the stepsize bound in
direction `d` for that component is less than `t_current`, set the element of `d_out` to
the distance from `p[i]` to the bound in the direction of `d[i]`. If the stepsize bound is
non-positive, set the element to 0.

By default it does not modify `d_out` because most manifolds don't have direction-specific
stepsize bounds, and general anisotropic bounds are handled differently.
"""
function set_stepsize_bound!(::AbstractManifold, d_out, p, d, t_current::Real)
    return d_out
end

function set_stepsize_bound!(M::ProductManifold, d_out, p, d, t_current::Real)
    map(
        (N, d_out_c, p_c, d_c) -> set_stepsize_bound!(N, d_out_c, p_c, d_c, t_current),
        M.manifolds,
        submanifold_components(M, d_out),
        submanifold_components(M, p),
        submanifold_components(M, d),
    )
    return d_out
end

@doc raw"""
    GeneralizedCauchyDirectionSubsolver{TX, T_HA, TFU <: AbstractSegmentHessianUpdater, TFT, TBI, TO}

Helper container for generalized Cauchy direction search. Stores a buffer for the
search direction projected onto the tangent cone at the bounds (`d_projected`), the quasi-Newton direction update `ha`, the
`hessian_segment_updater`, which computes certain values of the Hessian while advancing
segments, the list of bounds `F_list`, the bound indices `bounds_indices`, and the heap
`ordering`.
Instances are reused across segments during [`find_generalized_cauchy_direction!`](@ref) to
avoid allocations.
"""
struct GeneralizedCauchyDirectionSubsolver{
        TX,
        T_HA, TFU <: AbstractSegmentHessianUpdater, TFT <: Tuple{<:Real, Any}, TBI,
        TO <: Base.Order.Ordering,
    }
    d_projected::TX
    ha::T_HA
    hessian_segment_updater::TFU
    F_list::Vector{TFT}
    bounds_indices::TBI
    ordering::TO
end

function GeneralizedCauchyDirectionSubsolver(
        M::AbstractManifold, p, ha;
        hessian_segment_updater::AbstractSegmentHessianUpdater = get_default_hessian_segment_updater(M, p, ha)
    )
    bounds_indices = get_bounds_index(M)
    TInd = eltype(bounds_indices)
    TF = float(real(number_eltype(p)))
    F_list = Tuple{TF, TInd}[]
    sizehint!(F_list, length(bounds_indices) + 1)
    ordering = Base.By(first)
    return GeneralizedCauchyDirectionSubsolver(
        zero_vector(M, p), ha,
        hessian_segment_updater, F_list, bounds_indices, ordering
    )
end

function collect_isotropic_limits!(::AbstractManifold, ::Vector{<:Tuple{TF, Any}}, p, d)::Tuple{Bool, TF} where {TF <: Real}
    return false, convert(TF, Inf)
end

function collect_isotropic_limits!(M::ProductManifold, F_list::Vector{<:Tuple{TF, Any}}, p, d)::Tuple{Bool, TF} where {TF <: Real}
    has_finite_limit = false
    smallest_positive_limit = convert(TF, Inf)
    map(M.manifolds, submanifold_components(M, p), submanifold_components(M, d)) do Mi, p_i, d_i
        if !has_anisotropic_max_stepsize(Mi)
            tms = directional_max_stepsize(Mi, p_i, d_i)
            if isfinite(tms)
                push!(F_list, (tms, -1))
                has_finite_limit = true
                if tms < smallest_positive_limit
                    smallest_positive_limit = tms
                end
            end
        end
    end
    return has_finite_limit, smallest_positive_limit
end

"""
    find_generalized_cauchy_direction!(
        M::AbstractManifold,
        gcd::GeneralizedCauchyDirectionSubsolver, d_out, p, d, X
    )

Find generalized Cauchy direction looking from point `p` on manifold `M` in direction `d`
and save it to `d_out`. Gradient of the objective at `p` is `X`.

Elements of `d` that point out of the box at a variable that is already at its bound
(that is, with a zero breakpoint) are set to zero before the search, so the piecewise
quadratic model is minimized along the projected path of `d`.

The function returns a pair (status, max_stepsize) where `status` is a symbol describing
the result of the search, and `max_stepsize` is the maximum stepsize that can be taken in
the direction `d_out`.

The `status` can be one of the following:
* `:found_limited` if the point was found and a step of length at most the returned
  `max_stepsize`, which is at least 1, can be performed in direction `d_out` afterwards,
* `:found_unlimited` if the point was found and we can perform a step of length at most
  [`max_stepsize`](@ref)`(M, p, d_out)` in direction `d_out` afterwards,
* `:not_found` if `d`, with the elements described above set to zero, is not a descent
  direction of the model, or vanishes. In this case `d_out` is set to the zero vector.
"""
function find_generalized_cauchy_direction!(
        M::AbstractManifold,
        gcd::GeneralizedCauchyDirectionSubsolver{
            <:Any, <:Any,
            <:AbstractSegmentHessianUpdater, <:Tuple{TF, Any},
        },
        d_out, p, d, X
    ) where {TF <: Real}
    # `d_projected` is `d` with the elements that point out of the box at an active bound (zero
    # breakpoints) set to zero, i.e. the projection of `d` onto the tangent cone at `p`.
    # These variables cannot move along the projected path, so they are fixed from the
    # start. `d_out` may alias `d`, so everything below uses `d_projected`.
    d_projected = gcd.d_projected
    copyto!(M, d_projected, d)

    ordering = gcd.ordering
    F_list = gcd.F_list
    empty!(F_list)

    bounds_indices = gcd.bounds_indices

    # isotropic limits
    has_finite_limit, smallest_positive_limit = collect_isotropic_limits!(M, F_list, p, d)
    # anisotropic limits
    for i in bounds_indices
        # the bounds of `M` can have another number type than `p`
        sbi = convert(TF, get_stepsize_bound(M, p, d, i))::TF

        if sbi > 0
            push!(F_list, (sbi, i))
            if sbi < smallest_positive_limit
                smallest_positive_limit = sbi
            end
            has_finite_limit |= isfinite(sbi)
        else
            set_zero_at_index!(M, d_projected, i)
        end
    end

    # No positive breakpoint and no isotropic limit: the remaining part of `d_projected`
    # (if any) can be followed without limit.
    isempty(F_list) && push!(F_list, (convert(TF, Inf), -1))
    heapify!(F_list, ordering)

    f_prime = convert(TF, real(inner(M, p, X, d_projected)))::TF
    f_double_prime = convert(TF, real(hessian_value_diag(gcd.ha, M, p, d_projected)))::TF

    # `f_prime ≥ 0`: `d_projected` is not a descent direction of the model;
    # `f_double_prime = 0`: `d_projected` vanishes (the Hessian approximation is positive definite).
    # Return the zero vector so that the result cannot be mistaken for a descent direction.
    if f_prime >= 0 || iszero(f_double_prime)
        zero_vector!(M, d_out, p)
        return (:not_found, convert(TF, NaN))
    end

    dt_min = -f_prime / f_double_prime
    t_old = zero(TF)

    t_current, b = heappop!(F_list, ordering)
    dt = t_current - t_old

    init_updater!(M, gcd.hessian_segment_updater, p, d_projected, gcd.ha)
    # b can be -1 if it corresponds to the max stepsize limit on the manifold part
    while dt_min > dt && b != -1
        db = convert(TF, get_at_bound_index(M, d_projected, b))::TF
        gb = convert(TF, get_at_bound_index(M, X, b))::TF

        hv_eb_dz, hv_eb_d = convert(
            Tuple{TF, TF}, gcd.hessian_segment_updater(M, p, t_current, dt, b, db, gcd.ha)
        )::Tuple{TF, TF}

        f_prime += dt * f_double_prime - db * (gb + hv_eb_dz)
        f_double_prime += (2 * -db * hv_eb_d) + db^2 * convert(TF, hessian_value_diag(gcd.ha, M, p, UnitVector(b)))

        t_old = t_current

        # If f_prime is 0, we've found the local minimizer (GCD)
        if iszero(f_prime) || iszero(f_double_prime)
            # It means that GCD is at the beginning of the t_current, so we want to set dt_min to 0 (stay in the point)
            dt_min = zero(TF)
            break
        end

        dt_min = -f_prime / f_double_prime
        isempty(F_list) && break

        t_current, b = heappop!(F_list, ordering)
        dt = t_current - t_old
    end
    # the isotropic limit was reached before the minimizer of the current segment: stop there
    (b == -1) && (dt_min = min(dt_min, dt))

    dt_min = max(dt_min, zero(TF))
    t_old = t_old + dt_min
    copyto!(M, d_out, d_projected)
    d_out .*= t_old
    # by construction, there is no bound achievable before stepsize 1.0 in direction d_out
    # there first bound after that is achieved at smallest_positive_limit / t_old
    max_feasible_stepsize = max(one(TF), smallest_positive_limit / t_old)

    set_stepsize_bound!(M, d_out, p, d_projected, t_old)
    if has_finite_limit
        return (:found_limited, max_feasible_stepsize)
    else
        return (:found_unlimited, convert(TF, Inf))
    end
end

"""
    MaxStepsizeInDirectionSubsolver{TFT, TBI}

Helper container for finding the maximum stepsize in a direction.

# Fields

* `F_list::Vector{TFT}`: the bounds met along the direction, as `(stepsize, index)` pairs
* `bounds_indices::TBI`: the indices of the components that are bounded

## Constructor

    MaxStepsizeInDirectionSubsolver(M::AbstractManifold, p)

Initialize the `MaxStepsizeInDirectionSubsolver` for manifold `M` and point `p`. The `F_list`
is initialized to be empty and will be populated during the search for the maximum stepsize
in a direction. Floating point type of the elements bounds in `F_list` is determined by the
number type of `p`.

The `MaxStepsizeInDirectionSubsolver` can be reused for multiple different points and
directions on the same manifold, but it is not thread-safe.
"""
struct MaxStepsizeInDirectionSubsolver{TFT <: Tuple{<:Real, Any}, TBI}
    F_list::Vector{TFT}
    bounds_indices::TBI
end
function MaxStepsizeInDirectionSubsolver(M::AbstractManifold, p)
    bounds_indices = get_bounds_index(M)
    TInd = eltype(bounds_indices)
    TF = float(real(number_eltype(p)))
    F_list = Tuple{TF, TInd}[]
    sizehint!(F_list, length(bounds_indices) + 1)
    return MaxStepsizeInDirectionSubsolver{Tuple{TF, TInd}, typeof(bounds_indices)}(F_list, bounds_indices)
end

"""
    find_max_stepsize_in_direction(M::AbstractManifold, gcd::MaxStepsizeInDirectionSubsolver, p, d)

Find the maximum stepsize that can be performed from point `p` in direction `d`.

The function returns a pair (status, max_stepsize) where `status` is a symbol describing
the result of the search, and `max_stepsize` is the maximum stepsize that can be taken from
`p` in the direction `d`.

The `status` can be one of the following:
* `:found_limited` if a finite bound exists; `max_stepsize` is then the smallest positive
  stepsize bound,
* `:found_unlimited` if no finite bound exists; `max_stepsize` is then `Inf`,
* `:not_found` if no positive stepsize bound exists at all; `max_stepsize` is then `NaN`.
"""
function find_max_stepsize_in_direction(
        M::AbstractManifold,
        sdf::MaxStepsizeInDirectionSubsolver{<:Tuple{TF, Any}},
        p, d
    ) where {TF <: Real}

    F_list = sdf.F_list
    empty!(F_list)
    bounds_indices = sdf.bounds_indices

    # isotropic limits
    has_finite_limit, smallest_positive_limit = collect_isotropic_limits!(M, F_list, p, d)
    # anisotropic limits
    for i in bounds_indices
        # the bounds of `M` can have another number type than `p`
        sbi = convert(TF, get_stepsize_bound(M, p, d, i))::TF

        if sbi > 0
            push!(F_list, (sbi, i))
            if sbi < smallest_positive_limit
                smallest_positive_limit = sbi
            end
        end
        has_finite_limit |= isfinite(sbi)
    end

    if isempty(F_list)
        return (:not_found, convert(TF, NaN))
    end
    if has_finite_limit
        return (:found_limited, smallest_positive_limit)
    else
        return (:found_unlimited, convert(TF, Inf))
    end

end

function show(io::IO, qns::QuasiNewtonLimitedMemoryBoxDirectionUpdate)
    print(io, "QuasiNewtonLimitedMemoryBoxDirectionUpdate with internal state:\n")
    return print(io, qns.qn_du)
end
