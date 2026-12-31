# the gradient norm does not vanish at stationary points with active bounds,
# so on manifolds with box constraints the projected negative gradient is used instead
function _default_qn_stationarity_criterion(M::AbstractManifold, ε::Real)
    if has_anisotropic_max_stepsize(M)
        return StopWhenProjectedNegativeGradientNormLess(ε)
    else
        return StopWhenGradientNormLess(ε)
    end
end

@doc """
    QuasiNewtonState <: AbstractManoptSolverState

The [`AbstractManoptSolverState`](@ref) represents any quasi-Newton based method and stores
all necessary fields.

# Fields

$(_fields(:callbacks; add_properties = [:as_dict]))
* `direction_update`:              an [`AbstractQuasiNewtonDirectionUpdate`](@ref) rule.
* `η`:                             the current update direction
* `direction_update_reset`:        whether the direction update holds no curvature information,
  i.e. it was (re)initialized and [`update_hessian!`](@ref) has not been called since
* `linesearch_failure_behavior`:   a `Symbol` to specify how to handle a failed line search,
  see [`quasi_Newton`](@ref)
* `linesearch_status`:             the outcome of the last line search, one of `:not_searched`, `:success`,
  `:failure_accepted`, `:failure_restarted`, or `:failure_after_restart`
* `nondescent_direction_behavior`: a `Symbol` to specify how to handle directions that are not descent ones.
* `nondescent_direction_value`:    the value from the last inner product from checking for descent directions
$(_fields(:p; add_properties = [:as_Iterate]))
* `p_old`:                         the last iterate
* `preconditioner`:                a [`QuasiNewtonPreconditioner`](@ref)
* `sk`:                            the current step
$(_fields([:retraction_method, :stepsize]))
$(_fields(:stopping_criterion; name = "stop"))
$(_fields(:X; add_properties = [:as_Gradient]))
$(_fields([:vector_transport_method]))
* `X_old`:                         the last gradient
* `yk`:                            the current gradient difference


# Constructor

    QuasiNewtonState(M::AbstractManifold; kwargs...)

Generate the Quasi Newton state on the manifold `M`.

## Keyword arguments

$(_kwargs(:callbacks; add_properties = [:as_dict]))
* `direction_update=`[`QuasiNewtonLimitedMemoryDirectionUpdate`](@ref)`(M, p, InverseBFGS(), memory_size; vector_transport_method=vector_transport_method, initial_scale=initial_scale)`
$(_kwargs(:stopping_criterion; default = "`[`StopAfterIteration`](@ref)`(max(1000, memory_size))`$(_sc(:Any))[`StopWhenGradientNormLess`](@ref)`(1e-6)`, where [`StopWhenProjectedNegativeGradientNormLess`](@ref)`(1e-6)` replaces the gradient norm criterion on manifolds with box constraints, see [`has_anisotropic_max_stepsize`](@ref Manopt.has_anisotropic_max_stepsize)"))
* `initial_scale=1.0`: a relative initial scale. By default deactivated when using a preconditioner.
* `linesearch_failure_behavior=:accept`: how to handle a failed line search, see [`quasi_Newton`](@ref)
* `memory_size=min(manifold_dimension(M), 10)`: a shortcut to set the memory in the default direction update
* `nondescent_direction_behavior=:reinitialize_direction_update`: how to handle a direction that is not a descent direction, see [`quasi_Newton`](@ref)
$(_kwargs(:p; add_properties = [:as_Initial]))
* `preconditioner::Union{`[`QuasiNewtonPreconditioner`](@ref)`, Missing} = missing` specify a preconditioner or deactivate by passing `missing`.
$(_kwargs(:retraction_method))
$(_kwargs(:stepsize; default = "`[`default_stepsize`](@ref)`(M, `[`QuasiNewtonState`](@ref)`; retraction_method=retraction_method, vector_transport_method=vector_transport_method)"))
$(_kwargs(:vector_transport_method))
$(_kwargs(:X; add_properties = [:as_Memory]))

# See also

[`quasi_Newton`](@ref)
"""
mutable struct QuasiNewtonState{
        P, T, D <: AbstractQuasiNewtonDirectionUpdate,
        C <: AbstractDict{Symbol},
        SC <: StoppingCriterion, S <: Stepsize,
        RTR <: AbstractRetractionMethod, VT <: AbstractVectorTransportMethod,
        R, TPrecon <: QuasiNewtonPreconditioner,
    } <: AbstractGradientSolverState
    callbacks::C
    direction_update::D
    direction_update_reset::Bool
    η::T
    linesearch_failure_behavior::Symbol
    linesearch_status::Symbol
    nondescent_direction_behavior::Symbol
    nondescent_direction_value::R
    p::P
    p_old::P
    preconditioner::TPrecon
    sk::T
    retraction_method::RTR
    stepsize::S
    stop::SC
    vector_transport_method::VT
    yk::T
    X::T
    X_old::T
    function QuasiNewtonState(
            M::AbstractManifold;
            callbacks::C = Dict{Symbol, Function}(),
            p::P = rand(M),
            X::T = zero_vector(M, p),
            vector_transport_method::VTM = default_vector_transport_method(M, typeof(p)),
            preconditioner::Union{QuasiNewtonPreconditioner, Missing} = missing,
            initial_scale::Union{<:Real, Nothing} = ismissing(preconditioner) ? 1.0 : nothing,
            memory_size::Int = min(manifold_dimension(M), 10),
            direction_update::D = QuasiNewtonLimitedMemoryDirectionUpdate(
                M, p, InverseBFGS(), memory_size;
                vector_transport_method = vector_transport_method, initial_scale = initial_scale,
            ),
            stopping_criterion::SC = StopAfterIteration(max(1000, memory_size)) | _default_qn_stationarity_criterion(M, 1.0e-6),
            retraction_method::RM = default_retraction_method(M, typeof(p)),
            stepsize::S = default_stepsize(
                M, QuasiNewtonState;
                p = p,
                retraction_method = retraction_method, vector_transport_method = vector_transport_method,
            ),
            nondescent_direction_behavior::Symbol = :reinitialize_direction_update,
            linesearch_failure_behavior::Symbol = :accept,
            kwargs...,
        ) where {
            P, T, D <: AbstractQuasiNewtonDirectionUpdate, C <: AbstractDict{Symbol},
            SC <: StoppingCriterion, S <: Stepsize, RM <: AbstractRetractionMethod, VTM <: AbstractVectorTransportMethod,
        }
        precon = ismissing(preconditioner) ? QuasiNewtonPreconditioner((M, p, X) -> X) : preconditioner
        return QuasiNewtonState(;
            p = p, p_old = copy(M, p), η = copy(M, p, X), X = X, sk = copy(M, p, X), yk = copy(M, p, X),
            callbacks = callbacks, direction_update = direction_update, preconditioner = precon,
            retraction_method = retraction_method, stepsize = stepsize, stopping_criterion = stopping_criterion,
            X_old = copy(M, p, X), vector_transport_method = vector_transport_method,
            nondescent_direction_behavior = nondescent_direction_behavior, nondescent_direction_value = 0.0,
            linesearch_failure_behavior = linesearch_failure_behavior,
        )
    end
    function QuasiNewtonState(;
            callbacks::C,
            p::P, p_old::P, η::T, X::T, sk::T, yk::T, direction_update::D, preconditioner::TP,
            retraction_method::RTR, stepsize::S, stopping_criterion::SC, X_old::T, vector_transport_method::VTM,
            nondescent_direction_behavior::Symbol, nondescent_direction_value::R,
            linesearch_failure_behavior::Symbol = :accept,
        ) where {
            P, T, D <: AbstractQuasiNewtonDirectionUpdate, C <: AbstractDict{Symbol},
            SC <: StoppingCriterion, S <: Stepsize,
            RTR <: AbstractRetractionMethod, VTM <: AbstractVectorTransportMethod, R, TP <: QuasiNewtonPreconditioner,
        }
        if !(linesearch_failure_behavior in (:accept, :restart))
            throw(
                ArgumentError(
                    "Unknown linesearch_failure_behavior=:$(linesearch_failure_behavior), expected :accept or :restart."
                )
            )
        end
        return new{P, T, D, C, SC, S, RTR, VTM, R, TP}(
            callbacks, direction_update, true, η, linesearch_failure_behavior, :not_searched,
            nondescent_direction_behavior, nondescent_direction_value,
            p, p_old, preconditioner, sk, retraction_method, stepsize, stopping_criterion,
            vector_transport_method, yk, X, X_old
        )
    end
end
get_callbacks(qns::QuasiNewtonState) = qns.callbacks
function get_message(qns::QuasiNewtonState)
    # collect messages from
    # (1) direction update or the
    # (2) the step size and combine them
    # (3) the non-descent behavior verification message
    msg1 = get_message(qns.direction_update)
    msg2 = get_message(qns.stepsize)
    msg3 = ""
    if qns.linesearch_status === :failure_accepted
        msg3 = "The line search failed; the last trial step was accepted."
    elseif qns.linesearch_status === :failure_restarted
        msg3 = "The line search failed; the step was rejected and the direction update was reinitialized."
    elseif qns.linesearch_status === :failure_after_restart
        msg3 = "The line search failed although the direction update had just been reinitialized; the step was rejected."
    end
    msg4 = ""
    if qns.nondescent_direction_value > 0
        msg4 = "Computed direction is not a descent direction. The inner product evaluated to $(qns.nondescent_direction_value)."
        if qns.nondescent_direction_behavior === :step_towards_negative_gradient
            msg4 = "$(msg4) Resetting to negative gradient."
        end
    end
    return join(filter(!isempty, [msg1, msg2, msg3, msg4]), "\n")
end
additional_callbacks(::Type{<:QuasiNewtonState}) = [:Stepsize, :DirectionUpdate]
function Base.show(io::IO, qns::QuasiNewtonState)
    print(io, "QuasiNewtonState(; ")
    print(io, "callbacks = ", qns.callbacks, ", ")
    print(io, "direction_update = ", qns.direction_update, ", p = ", qns.p, ", p_old = ", qns.p_old)
    print(io, ", η = ", qns.η, ", X = ", qns.X, ", sk = ", qns.sk, ", yk = ", qns.yk, ", ")
    print(io, "linesearch_failure_behavior = ", qns.linesearch_failure_behavior, ", ")
    print(io, "nondescent_direction_behavior = ", qns.nondescent_direction_behavior, ", nondescent_direction_value = ", qns.nondescent_direction_value, ", ")
    print(io, "preconditioner = ", qns.preconditioner, ", retraction_method = ", qns.retraction_method, ", stepsize = ", qns.stepsize, ", ")
    print(io, "stopping_criterion = ", qns.stop, ", X_old = ", qns.X_old, ", vector_transport_method = ", qns.vector_transport_method)
    return print(io, ")")
end
function status_summary(qns::QuasiNewtonState; context::Symbol = :default)
    (context === :short) && return repr(qns)
    (context === :inline) && return "A solver state for the quasi Newton solver$(_iteration_suffix(qns))"
    as = _callbacks_summary(qns)
    s = """
    # Solver state for `Manopt.jl`s Quasi Newton Method
    $(_iterations_str(qns))
    ## Parameters$(as)
    * direction update:        $(status_summary(qns.direction_update; context = :inline))
    * line search failure:     $(qns.linesearch_failure_behavior)
    * retraction method:       $(qns.retraction_method)
    * vector transport method: $(qns.vector_transport_method)

    ## Stepsize
    $(_in_str(status_summary(qns.stepsize; context = context); indent = 0, headers = 1))

    ## Stopping criterion
    $(_in_str(status_summary(qns.stop; context = context); indent = 0, headers = 1))
    The algorithm converged: $(_converged_str(qns))"""
    return s
end
function set_iterate!(qns::QuasiNewtonState, M, p)
    copyto!(M, qns.p, p)
    return qns
end
function set_gradient!(qns::QuasiNewtonState, M, p, X)
    copyto!(M, qns.X, p, X)
    return qns
end
# the line search failed although the direction update held no curvature information,
# which can only happen for `linesearch_failure_behavior=:restart`
is_stuck(qns::QuasiNewtonState) = qns.linesearch_status === :failure_after_restart
# for `linesearch_failure_behavior=:restart`, a failed line search keeps the iterate
function has_accepted_step(qns::QuasiNewtonState)
    return qns.linesearch_status !== :failure_restarted &&
        qns.linesearch_status !== :failure_after_restart
end

function default_stepsize(M::AbstractManifold, ::Type{QuasiNewtonState}; p = rand(M), kwargs...)
    R = real(float(number_eltype(p)))
    return Manopt.WolfePowellLinesearchStepsize(
        M, p; stop_when_stepsize_less = R(1.0e-10), kwargs...
    )
end
_doc_QN_init_scaling = raw"``\frac{s⟨s_k,y_k⟩_{p_k}}{\lVert y_k\rVert_{p_k}^2}``"
_doc_QN = """
    quasi_Newton(M, f, grad_f, p=rand(M); kwargs...)
    quasi_Newton(M, gradient_objective, p; kwargs...)
    quasi_Newton!(M, f, grad_f, p; kwargs...)
    quasi_Newton!(M, gradient_objective, p; kwargs...)

Perform a quasi Newton iteration to solve

$(_problem(:Default))

with start point `p`. The iterations can be done in-place of `p`, which is used as ``p^{(0)}``.
The ``k``th iteration consists of

1. Compute the search direction ``η^{(k)} = -$(_tex(:Cal, "B"))_k [$(_tex(:grad))f (p^{(k)})]`` or solve ``$(_tex(:Cal, "H"))_k [η^{(k)}] = -$(_tex(:grad))f (p^{(k)})``.
2. Determine a suitable stepsize ``α_k`` along the curve ``γ(α) = R_{p^{(k)}}(α η^{(k)})``, usually by using [`WolfePowellLinesearch`](@ref).
3. Compute ``p^{(k+1)} = R_{p^{(k)}}(α_k η^{(k)})``.
4. Define ``s_k = $(_tex(:Cal, "T"))_{p^{(k)}, α_k η^{(k)}}(α_k η^{(k)})`` and ``y_k = β_k^{-1}$(_tex(:grad))f(p^{(k+1)}) - $(_tex(:Cal, "T"))_{p^{(k)}, α_k η^{(k)}}($(_tex(:grad))f(p^{(k)}))``, where ``$(_tex(:Cal, "T"))`` denotes a vector transport and ``β_k = $(_tex(:frac, _tex(:norm, "α_k η^{(k)}"; index = "p^{(k)}"), _tex(:norm, "s_k"; index = "p^{(k+1)}")))`` the locking condition scale.
5. Compute the new approximate Hessian ``H_{k+1}`` or its inverse ``B_{k+1}``.

# Input

$(_args([:M, :f, :grad_f, :p]))

$(_note(:GradientObjective))

# Keyword arguments

* `basis::AbstractBasis=`[`default_basis`](@extref `ManifoldsBase.default_basis-Union{Tuple{T}, Tuple{AbstractManifold, Type{T}}} where T`)`(M, typeof(p))`:
  basis to use within each of the tangent spaces to represent
  the Hessian (inverse) for the cases where it is stored in full (matrix) form.
$(_kwargs(:callbacks; add_properties = [:process_note]))
* `cautious_update::Bool=false`:
   whether or not to use the [`QuasiNewtonCautiousDirectionUpdate`](@ref)
   which wraps the `direction_update`.
* `cautious_function=(x) -> x * 1e-4`:
  a monotone increasing function for the cautious update that is zero at ``x=0``
  and strictly increasing at ``0``. It is evaluated at the norm of the projected negative
  gradient, which is the norm of the gradient on manifolds without box constraints,
  see [`QuasiNewtonCautiousDirectionUpdate`](@ref)
* `cautious_retest::Bool`: whether the cautious update of a limited memory update also tests the
  stored pairs against its decision rule after each vector transport, see
  [`QuasiNewtonCautiousDirectionUpdate`](@ref). The default is `false` if `vector_transport_method`
  is the [`ParallelTransport`](@extref `ManifoldsBase.ParallelTransport`), which is isometric,
  on product manifolds in every component, and `true` otherwise.
$(_kwargs(:differential))
* `direction_update=`[`InverseBFGS`](@ref)`()`:
  the [`AbstractQuasiNewtonUpdateRule`](@ref) to use.
$(_kwargs(:evaluation; add_properties = [:GradientExample]))
* `initial_operator=Matrix{Float64}(I, n, n)`:
   initial matrix to use in case the Hessian (inverse) approximation is stored as a full matrix,
   that is `n=manifold_dimension(M)`. This matrix is only allocated for the full matrix case.
   See also `initial_scale`.
* `initial_scale=1.0`: the scale `s` in $(_doc_QN_init_scaling) of the initial Hessian approximation,
  see also `initial_operator`. Set to `nothing` by default when using a `preconditioner`.
* `linesearch_failure_behavior=:accept`: how to proceed when the line search reports a failure,
  see [`has_failed`](@ref Manopt.has_failed), for example when
  [`HagerZhangLinesearch`](@ref) reaches its limit on function evaluations. This can be
  * `:accept`: the last trial step of the line search is accepted and the iteration continues.
  * `:restart`: as in L-BFGS-B [ByrdLuNocedalZhu:1995](@cite), the step is rejected, i.e. the
    iterate is kept, and the direction update is reinitialized, so the next iteration starts
    from the same point with no curvature information.
    If the line search fails again before any curvature information was gathered,
    the step is rejected and [`StopWhenStuck`](@ref) indicates to stop.
    This criterion is part of the default `stopping_criterion=` for this behavior;
    include it when specifying a custom stopping criterion, since otherwise the solver
    keeps retrying from the same iterate until the custom criterion indicates to stop.
* `memory_size::Int=min(manifold_dimension(M), 10)`: limited memory, number of ``s_k, y_k`` to store.
   Without memory, that is for `memory_size=0`, the direction is the (preconditioned) negative gradient.
   Set to a negative value to use a full memory (matrix) representation. The matrix representation
   currently does not support box constraints like those of a [`Hyperrectangle`](@extref `Manifolds.Hyperrectangle`).
* `model_decrease_factor=1e-4`: on manifolds with box constraints, i.e. an anisotropic maximal
  step size like a [`Hyperrectangle`](@extref `Manifolds.Hyperrectangle`), the generalized
  Cauchy direction computed from the quasi-Newton direction is only used if it decreases the
  quadratic model by at least `model_decrease_factor` times a reference value, see
  [`QuasiNewtonLimitedMemoryBoxDirectionUpdate`](@ref). Otherwise it is treated as a
  non-descent direction, see `nondescent_direction_behavior`. `0` deactivates this test.
* `nondescent_direction_behavior=:reinitialize_direction_update`:
  specify how non-descent direction is handled. This can be
  * `:step_towards_negative_gradient`: the direction is replaced with negative gradient, a message is stored.
  * `:ignore`: the verification is not performed, so any computed direction is accepted. No message is stored.
  * `:reinitialize_direction_update`: discards operator state stored in direction update rules.
  * any other value performs the verification, keeps the direction but stores a message.
  A stored message can be displayed using [`DebugMessages`](@ref).
* `nonpositive_curvature_behavior=:ignore`: how the limited memory update handles stored pairs ``s_k, y_k`` with
  nonpositive inner product, either `:ignore` or `:byrd`, see [`QuasiNewtonLimitedMemoryDirectionUpdate`](@ref).
* `preconditioner=missing` specify a preconditioner, either
  * the default `missing` does not activate a preconditioning
  * a function of the form `(M, p, X) -> Y` or mutating `(M, Y, p, X) -> Y` depending on the `evaluation`
  * a [`QuasiNewtonPreconditioner`](@ref), see its docs for more details on the preconditioner.
  Note that the preconditioner is applied to the gradient, i.e. the right hand side _before_ solving the linear system.
* `project!=copyto!`: for numerical stability it is possible to project onto the tangent space after every iteration.
  the function has to work inplace of `Y`, that is `(M, Y, p, X) -> Y`, where `X` and `Y` can be the same memory.
$(_kwargs(:retraction_method))
$(_kwargs(:stepsize; default = "`[`WolfePowellLinesearch`](@ref)`(; retraction_method=retraction_method, vector_transport_method=vector_transport_method, stop_when_stepsize_less=1e-10)"))
$(_kwargs(:stopping_criterion; default = "`[`StopAfterIteration`](@ref)`(max(1000, memory_size))`$(_sc(:Any))[`StopWhenGradientNormLess`](@ref)`(1e-6)`, for `linesearch_failure_behavior=:restart` additionally `$(_sc(:Any))[`StopWhenStuck`](@ref)`()"))
  On manifolds with box constraints, i.e. an anisotropic maximal step size like a
  [`Hyperrectangle`](@extref `Manifolds.Hyperrectangle`), [`StopWhenGradientNormLess`](@ref) is
  replaced by [`StopWhenProjectedNegativeGradientNormLess`](@ref)`(1e-6)`, since the norm of the
  gradient does not vanish at stationary points with active bounds.
* `sy_tol=1e-8`: the tolerance used by the `:byrd` variant of `nonpositive_curvature_behavior`, see [`QuasiNewtonLimitedMemoryDirectionUpdate`](@ref).
$(_kwargs(:vector_transport_method))

$(_note(:OtherKeywords))

$(_note(:TutorialMode))

$(_note(:OutputSection))
"""

@doc "$(_doc_QN)"
function quasi_Newton(
        M::AbstractManifold, f::TF, grad_f::TDF, p = rand(M);
        evaluation::AbstractEvaluationType = AllocatingEvaluation(), differential = missing,
        kwargs...,
    ) where {TF, TDF}
    p_ = maybe_wrap_variable(p)
    mgo = ManifoldGradientObjective(f, grad_f; differential = differential, evaluation = evaluation, p = p)
    rs = quasi_Newton(M, mgo, p_; evaluation = evaluation, kwargs...)
    return maybe_unwrap_variable(p, rs)
end
function quasi_Newton(
        M::AbstractManifold, mgo::O, p; kwargs...
    ) where {O <: Union{AbstractManifoldFirstOrderObjective, AbstractDecoratedManifoldObjective}}
    keywords_accepted(quasi_Newton; kwargs...)
    q = copy(M, p)
    return quasi_Newton!(M, mgo, q; kwargs...)
end
calls_with_kwargs(::typeof(quasi_Newton)) = (quasi_Newton!,)

@doc "$(_doc_QN)"
quasi_Newton!(M::AbstractManifold, params...; kwargs...)
function quasi_Newton!(
        M::AbstractManifold, f::TF, grad_f::TDF, p;
        differential = missing,
        evaluation::AbstractEvaluationType = AllocatingEvaluation(),
        kwargs...,
    ) where {TF, TDF}
    mgo = ManifoldGradientObjective(
        f, grad_f; differential = differential, evaluation = evaluation
    )
    return quasi_Newton!(M, mgo, p; evaluation = evaluation, kwargs...)
end
function quasi_Newton!(
        M::AbstractManifold, mgo::O, p;
        callbacks = Dict{Symbol, Function}(),
        cautious_update::Bool = false,
        cautious_function::Function = x -> x * 1.0e-4,
        debug = is_tutorial_mode() ? [DebugWarnIfGradientNormTooLarge()] : [],
        retraction_method::AbstractRetractionMethod = default_retraction_method(M, typeof(p)),
        vector_transport_method::AbstractVectorTransportMethod = default_vector_transport_method(
            M, typeof(p)
        ),
        cautious_retest::Bool = !_is_parallel_transport(vector_transport_method),
        basis::AbstractBasis = default_basis(M, typeof(p)),
        direction_update::AbstractQuasiNewtonUpdateRule = InverseBFGS(),
        memory_size::Int = min(manifold_dimension(M), 10),
        (project!) = (copyto!),
        initial_operator::AbstractMatrix = (
            if memory_size >= 0
                fill(1.0, 0, 0) # don't allocate `initial_operator` for limited memory operation
            else
                Matrix{Float64}(I, manifold_dimension(M), manifold_dimension(M))
            end
        ),
        preconditioner = missing,
        evaluation::AbstractEvaluationType = AllocatingEvaluation(),
        initial_scale::Union{<:Real, Nothing} = ismissing(preconditioner) ? 1.0 : nothing,
        stepsize::Union{Stepsize, ManifoldDefaultsFactory} = default_stepsize(
            M, QuasiNewtonState;
            p = p,
            retraction_method = retraction_method,
            vector_transport_method = vector_transport_method,
        ),
        linesearch_failure_behavior::Symbol = :accept,
        stopping_criterion::StoppingCriterion = if linesearch_failure_behavior === :restart
            StopAfterIteration(max(1000, memory_size)) | _default_qn_stationarity_criterion(M, 1.0e-6) |
                StopWhenStuck()
        else
            StopAfterIteration(max(1000, memory_size)) | _default_qn_stationarity_criterion(M, 1.0e-6)
        end,
        nondescent_direction_behavior::Symbol = :reinitialize_direction_update,
        nonpositive_curvature_behavior::Symbol = :ignore,
        sy_tol::Real = 1.0e-8,
        model_decrease_factor::Real = 1.0e-4,
        kwargs...,
    ) where {
        O <: Union{AbstractManifoldFirstOrderObjective, AbstractDecoratedManifoldObjective},
    }
    keywords_accepted(quasi_Newton!; kwargs...)
    local local_dir_upd # COV_EXCL_LINE
    if memory_size >= 0
        local_dir_upd = QuasiNewtonLimitedMemoryDirectionUpdate(
            M, p, direction_update, memory_size;
            initial_scale = initial_scale,
            (project!) = (project!),
            vector_transport_method = vector_transport_method,
            nonpositive_curvature_behavior = nonpositive_curvature_behavior,
            sy_tol = sy_tol,
        )
        if has_anisotropic_max_stepsize(M)
            local_dir_upd = QuasiNewtonLimitedMemoryBoxDirectionUpdate(
                local_dir_upd; model_decrease_factor = model_decrease_factor
            )
        end
    else
        has_anisotropic_max_stepsize(M) && @warn """
        A quasi-Newton update that stores a full matrix currently does not take box constraints into account,
        so the solver can stop at a point that is not stationary.
        Use a limited memory update, that is a nonnegative `memory_size`, on the manifold
        $(M).
        """
        local_dir_upd = QuasiNewtonMatrixDirectionUpdate(
            M, direction_update, basis, initial_operator;
            initial_scale = initial_scale,
            vector_transport_method = vector_transport_method,
        )
    end
    if cautious_update
        local_dir_upd = QuasiNewtonCautiousDirectionUpdate(
            local_dir_upd; θ = cautious_function, retest = cautious_retest
        )
    end
    dmgo = decorate_objective!(M, mgo; kwargs...)
    mp = DefaultManoptProblem(M, dmgo)
    qns = QuasiNewtonState(
        M;
        p = p,
        callbacks = process_callbacks_arg(callbacks, QuasiNewtonState),
        direction_update = local_dir_upd,
        nondescent_direction_behavior = nondescent_direction_behavior,
        linesearch_failure_behavior = linesearch_failure_behavior,
        stopping_criterion = stopping_criterion,
        preconditioner = if preconditioner isa Function
            QuasiNewtonPreconditioner(preconditioner; evaluation = evaluation)
        else
            preconditioner
        end,
        stepsize = _produce_type(stepsize, M, p),
        retraction_method = retraction_method,
        vector_transport_method = vector_transport_method,
    )
    dqns = decorate_state!(qns; debug = debug, kwargs...)
    solve!(mp, dqns)
    return get_solver_return(get_objective(mp), dqns)
end
calls_with_kwargs(::typeof(quasi_Newton!)) = (decorate_objective!, decorate_state!)

function _get_max_stepsize(M::AbstractManifold, qns::QuasiNewtonState)
    current_max_stepsize = get_parameter(qns.direction_update, Val(:max_stepsize))
    if !isnothing(current_max_stepsize) && !isfinite(current_max_stepsize)
        return directional_max_stepsize(M, qns.p, qns.η)
    else
        return current_max_stepsize
    end
end

function initialize_solver!(amp::AbstractManoptProblem, qns::QuasiNewtonState)
    M = get_manifold(amp)
    get_gradient!(amp, qns.X, qns.p)
    qns.nondescent_direction_value = zero(qns.nondescent_direction_value)
    copyto!(M, qns.sk, qns.p, qns.X)
    copyto!(M, qns.yk, qns.p, qns.X)
    initialize_update!(qns.direction_update)
    qns.direction_update_reset = true
    qns.linesearch_status = :not_searched
    initialize_stepsize!(qns.stepsize)
    return qns
end
function step_solver!(mp::AbstractManoptProblem, qns::QuasiNewtonState, k)
    M = get_manifold(mp)
    # qns.X should be the correct gradient at qns.p from initialization or the previous step
    qns.direction_update(qns.η, mp, qns)
    current_max_stepsize = _get_max_stepsize(M, qns)
    if !(qns.nondescent_direction_behavior === :ignore)
        qns.nondescent_direction_value = real(inner(M, qns.p, qns.η, qns.X))
        if qns.nondescent_direction_value >= 0
            if qns.nondescent_direction_behavior === :step_towards_negative_gradient ||
                    qns.nondescent_direction_behavior === :reinitialize_direction_update
                copyto!(M, qns.η, qns.X)
                qns.η .*= -1
                current_max_stepsize = _get_max_stepsize(M, qns)
            end
            if qns.nondescent_direction_behavior === :reinitialize_direction_update
                initialize_update!(qns.direction_update)
                qns.direction_update_reset = true
                # update direction after reinitialization to get a valid one
                qns.direction_update(qns.η, mp, qns)
                current_max_stepsize = _get_max_stepsize(M, qns)
            end
        end
    end
    callback(:DirectionUpdate, mp, qns, k)
    local α # COV_EXCL_LINE
    if isnothing(current_max_stepsize)
        α = qns.stepsize(mp, qns, k, qns.η; gradient = qns.X)
    else
        α = qns.stepsize(mp, qns, k, qns.η; gradient = qns.X, stop_when_stepsize_exceeds = current_max_stepsize)
    end
    callback(:Stepsize, mp, qns, k)
    if has_failed(qns.stepsize)
        if qns.linesearch_failure_behavior === :restart
            # as in L-BFGS-B: reject the step, keep the iterate and its gradient and restart
            # without curvature information; failing again directly after a restart stops.
            qns.linesearch_status = qns.direction_update_reset ? :failure_after_restart : :failure_restarted
            initialize_update!(qns.direction_update)
            qns.direction_update_reset = true
            return qns
        end
        qns.linesearch_status = :failure_accepted
    else
        qns.linesearch_status = :success
    end
    copyto!(M, qns.p_old, get_iterate(qns))
    ManifoldsBase.retract_fused!(M, qns.p, qns.p, qns.η, α, qns.retraction_method)
    qns.η .*= α
    # β is 0/0 if the step α η vanishes, for α = 0 or at a critical point
    step_vanishes = iszero(α) || iszero(norm(M, qns.p_old, qns.η))
    β = step_vanishes ? one(α) : locking_condition_scale(M, qns.direction_update, qns.p_old, qns.η, qns.p, get_update_vector_transport(qns.direction_update))
    vector_transport_to!(
        M, qns.sk, qns.p_old, qns.η, qns.p, get_update_vector_transport(qns.direction_update),
    )
    vector_transport_to!(
        M, qns.X, qns.p_old, qns.X, qns.p, get_update_vector_transport(qns.direction_update)
    )
    copyto!(M, qns.X_old, qns.p, qns.X)
    get_gradient!(mp, qns.X, qns.p)
    qns.yk .= qns.X ./ β .- qns.X_old
    # a vanishing step carries no curvature information
    if !step_vanishes
        update_hessian!(qns.direction_update, mp, qns, qns.p_old, k)
        qns.direction_update_reset = false
    end
    return qns
end

function locking_condition_scale(
        M::AbstractManifold, ::AbstractQuasiNewtonDirectionUpdate, p_old, X, p, vtm
    )
    return norm(M, p_old, X) / norm(M, p, vector_transport_to(M, p_old, X, p, vtm))
end

@doc """
    update_hessian!(d::AbstractQuasiNewtonDirectionUpdate, amp, st, p_old, k)

update the Hessian within the [`QuasiNewtonState`](@ref) `st` given an [`AbstractManoptProblem`](@ref) `amp`
as well as an [`AbstractQuasiNewtonDirectionUpdate`](@ref) `d` and the last iterate `p_old`.
Note that the current (`k`th) iterate is already stored in [`get_iterate`](@ref)`(st)`.

See also [`AbstractQuasiNewtonUpdateRule`](@ref) and its subtypes for the different rules
that are available within `d`.
"""
update_hessian!(d::AbstractQuasiNewtonDirectionUpdate, ::Any, ::Any, ::Any, ::Any)

function update_hessian!(
        d::QuasiNewtonMatrixDirectionUpdate{InverseBFGS},
        mp::AbstractManoptProblem, st::AbstractManoptSolverState, p_old, iter,
    )
    M = get_manifold(mp)
    p = get_iterate(st)
    update_basis!(d.basis, M, p_old, p, d.vector_transport_method)
    yk_c = get_coordinates(M, p, st.yk, d.basis)
    sk_c = get_coordinates(M, p, st.sk, d.basis)
    skyk_c = real(inner(M, p, st.sk, st.yk))
    if iter == 1 && !isnothing(d.initial_scale)
        d.matrix = d.initial_scale * skyk_c / real(inner(M, p, st.yk, st.yk)) * d.matrix
    end
    d.matrix =
        (I - sk_c * yk_c' / skyk_c) * d.matrix * (I - yk_c * sk_c' / skyk_c) +
        sk_c * sk_c' / skyk_c
    return d
end

# BFGS update
function update_hessian!(
        d::QuasiNewtonMatrixDirectionUpdate{BFGS}, mp::AbstractManoptProblem, st, p_old, iter
    )
    M = get_manifold(mp)
    p = get_iterate(st)
    update_basis!(d.basis, M, p_old, p, d.vector_transport_method)
    yk_c = get_coordinates(M, p, st.yk, d.basis)
    sk_c = get_coordinates(M, p, st.sk, d.basis)
    skyk_c = real(inner(M, p, st.sk, st.yk))
    if iter == 1 && !isnothing(d.initial_scale)
        d.matrix = d.initial_scale * real(inner(M, p, st.yk, st.yk)) / skyk_c * d.matrix
    end
    d.matrix =
        d.matrix + yk_c * yk_c' / skyk_c -
        d.matrix * sk_c * sk_c' * d.matrix / dot(sk_c, d.matrix * sk_c)
    return d
end

# Inverse DFP update
function update_hessian!(
        d::QuasiNewtonMatrixDirectionUpdate{InverseDFP},
        mp::AbstractManoptProblem, st::AbstractManoptSolverState, p_old, iter,
    )
    M = get_manifold(mp)
    p = get_iterate(st)
    update_basis!(d.basis, M, p_old, p, d.vector_transport_method)
    yk_c = get_coordinates(M, p, st.yk, d.basis)
    sk_c = get_coordinates(M, p, st.sk, d.basis)
    skyk_c = real(inner(M, p, st.sk, st.yk))
    if iter == 1 && !isnothing(d.initial_scale)
        d.matrix = d.initial_scale * real(inner(M, p, st.sk, st.sk)) / skyk_c * d.matrix
    end
    d.matrix =
        d.matrix + sk_c * sk_c' / skyk_c -
        d.matrix * yk_c * yk_c' * d.matrix / dot(yk_c, d.matrix * yk_c)
    return d
end

# DFP update
function update_hessian!(
        d::QuasiNewtonMatrixDirectionUpdate{DFP},
        mp::AbstractManoptProblem, st::AbstractManoptSolverState, p_old, iter,
    )
    M = get_manifold(mp)
    p = get_iterate(st)
    update_basis!(d.basis, M, p_old, p, d.vector_transport_method)
    yk_c = get_coordinates(M, p, st.yk, d.basis)
    sk_c = get_coordinates(M, p, st.sk, d.basis)
    skyk_c = real(inner(M, p, st.sk, st.yk))
    if iter == 1 && !isnothing(d.initial_scale)
        d.matrix = d.initial_scale * skyk_c / real(inner(M, p, st.sk, st.sk)) * d.matrix
    end
    d.matrix =
        (I - yk_c * sk_c' / skyk_c) * d.matrix * (I - sk_c * yk_c' / skyk_c) +
        yk_c * yk_c' / skyk_c
    return d
end

# Inverse SR-1 update
function update_hessian!(
        d::QuasiNewtonMatrixDirectionUpdate{InverseSR1},
        mp::AbstractManoptProblem, st::AbstractManoptSolverState, p_old, ::Int,
    )
    M = get_manifold(mp)
    p = get_iterate(st)
    update_basis!(d.basis, M, p_old, p, d.vector_transport_method)
    yk_c = get_coordinates(M, p, st.yk, d.basis)
    sk_c = get_coordinates(M, p, st.sk, d.basis)

    # computing the new matrix which represents the approximating operator in the next iteration
    srvec = sk_c - d.matrix * yk_c
    if d.update.r < 0 || abs(dot(srvec, yk_c)) >= d.update.r * norm(srvec) * norm(yk_c)
        d.matrix = d.matrix + srvec * srvec' / (srvec' * yk_c)
    end
    return d
end

# SR-1 update
function update_hessian!(
        d::QuasiNewtonMatrixDirectionUpdate{SR1},
        mp::AbstractManoptProblem, st::AbstractManoptSolverState, p_old, ::Int,
    )
    M = get_manifold(mp)
    p = get_iterate(st)
    update_basis!(d.basis, M, p_old, p, d.vector_transport_method)
    yk_c = get_coordinates(M, p, st.yk, d.basis)
    sk_c = get_coordinates(M, p, st.sk, d.basis)

    # computing the new matrix which represents the approximating operator in the next iteration
    srvec = yk_c - d.matrix * sk_c
    if d.update.r < 0 || abs(dot(srvec, sk_c)) >= d.update.r * norm(srvec) * norm(sk_c)
        d.matrix = d.matrix + srvec * srvec' / (srvec' * sk_c)
    end
    return d
end

# Inverse Broyden update
function update_hessian!(
        d::QuasiNewtonMatrixDirectionUpdate{InverseBroyden},
        mp::AbstractManoptProblem, st::AbstractManoptSolverState, p_old, ::Int,
    )
    M = get_manifold(mp)
    p = get_iterate(st)
    update_basis!(d.basis, M, p_old, p, d.vector_transport_method)
    yk_c = get_coordinates(M, p, st.yk, d.basis)
    sk_c = get_coordinates(M, p, st.sk, d.basis)
    skyk_c = real(inner(M, p, st.sk, st.yk))
    ykBkyk_c = yk_c' * d.matrix * yk_c

    φ = update_broyden_factor!(d, sk_c, yk_c, skyk_c, ykBkyk_c, d.update.update_rule)
    # computing the new matrix which represents the approximating operator in the next iteration
    d.matrix =
        d.matrix - (d.matrix * yk_c * yk_c' * d.matrix) / ykBkyk_c +
        (sk_c * sk_c') / skyk_c +
        φ *
        ykBkyk_c *
        (sk_c / skyk_c - (d.matrix * yk_c) / ykBkyk_c) *
        (sk_c / skyk_c - (d.matrix * yk_c) / ykBkyk_c)'
    return d
end

# Broyden update
function update_hessian!(
        d::QuasiNewtonMatrixDirectionUpdate{Broyden},
        mp::AbstractManoptProblem, st::AbstractManoptSolverState, p_old, ::Int,
    )
    M = get_manifold(mp)
    p = get_iterate(st)
    update_basis!(d.basis, M, p_old, p, d.vector_transport_method)
    yk_c = get_coordinates(M, p, st.yk, d.basis)
    sk_c = get_coordinates(M, p, st.sk, d.basis)
    skyk_c = real(inner(M, p, st.sk, st.yk))
    skHksk_c = sk_c' * d.matrix * sk_c

    φ = update_broyden_factor!(d, sk_c, yk_c, skyk_c, skHksk_c, d.update.update_rule)
    # computing the new matrix which represents the approximating operator in the next iteration
    d.matrix =
        d.matrix - (d.matrix * sk_c * sk_c' * d.matrix) / skHksk_c +
        (yk_c * yk_c') / skyk_c +
        φ *
        skHksk_c *
        (yk_c / skyk_c - (d.matrix * sk_c) / skHksk_c) *
        (yk_c / skyk_c - (d.matrix * sk_c) / skHksk_c)'
    return d
end

function update_broyden_factor!(d, sk_c, yk_c, skyk_c, skHksk_c, s::Symbol)
    return update_broyden_factor!(d, sk_c, yk_c, skyk_c, skHksk_c, Val(s))
end

function update_broyden_factor!(d, ::Any, ::Any, ::Any, ::Any, ::Val{:constant})
    return d.update.φ
end

function update_broyden_factor!(d, ::Any, yk_c, skyk_c, skHksk_c, ::Val{:Davidon})
    yk_c_c = d.matrix \ yk_c
    ykyk_c_c = yk_c' * yk_c_c
    u = skyk_c <= 2 * (skHksk_c * ykyk_c_c) / (skHksk_c + ykyk_c_c)
    u && (d.update.φ = (skyk_c * (ykyk_c_c - skyk_c)) / (skHksk_c * ykyk_c_c - skyk_c^2))
    (!u) && (d.update.φ = skyk_c / (skyk_c - skHksk_c))
    return d.update.φ
end

function update_broyden_factor!(d, sk_c, ::Any, skyk_c, ykBkyk_c, ::Val{:InverseDavidon})
    sk_c_c = d.matrix \ sk_c
    sksk_c_c = sk_c' * sk_c_c
    u = skyk_c <= 2 * (ykBkyk_c * sksk_c_c) / (ykBkyk_c + sksk_c_c)
    u && (d.update.φ = (skyk_c * (sksk_c_c - skyk_c)) / (ykBkyk_c * sksk_c_c - skyk_c^2))
    (!u) && (d.update.φ = skyk_c / (skyk_c - ykBkyk_c))
    return d.update.φ
end

function update_basis!(
        b::AbstractBasis, ::AbstractManifold, ::P, ::P, ::AbstractVectorTransportMethod
    ) where {P}
    return b
end

function update_basis!(
        b::CachedBasis, M::AbstractManifold, p::P, q::P, m::AbstractVectorTransportMethod
    ) where {P}
    # transport all basis tangent vectors in the tangent space of the next iterate
    for v in b.data
        vector_transport_to!(M, v, p, v, q, m)
    end
    return b
end

# the norm of the projected negative gradient at `p_old`, recorded when the direction was
# computed there; evaluate the gradient only if no norm was recorded since the last update
function _cautious_projected_gradient_norm!(d::QuasiNewtonCautiousDirectionUpdate, mp::AbstractManoptProblem, p_old)
    h = if isnan(d.projected_gradient_norm)
        _projected_gradient_norm(get_manifold(mp), p_old, get_gradient(mp, p_old))
    else
        d.projected_gradient_norm
    end
    d.projected_gradient_norm = NaN
    return h
end

# Cautious update
function update_hessian!(
        d::QuasiNewtonCautiousDirectionUpdate{U},
        mp::AbstractManoptProblem, st::AbstractManoptSolverState, p_old, iter,
    ) where {U <: AbstractQuasiNewtonDirectionUpdate}
    M = get_manifold(mp)
    p = get_iterate(st)
    # computing the bound used in the decision rule
    bound = d.θ(_cautious_projected_gradient_norm!(d, mp, p_old))
    sk_normsq = norm(M, p, st.sk)^2
    if sk_normsq != 0 && real(inner(M, p, st.sk, st.yk) / sk_normsq) >= bound
        update_hessian!(d.update, mp, st, p_old, iter)
    else
        # the matrix is kept, but the basis is still transported to the new tangent space
        (d.update isa QuasiNewtonMatrixDirectionUpdate) &&
            update_basis!(d.update.basis, M, p_old, p, d.update.vector_transport_method)
    end
    return d
end

function fill_rho_i!(M::AbstractManifold, p, d::QuasiNewtonLimitedMemoryDirectionUpdate, i::Int)
    v = real(inner(M, p, d.memory_s[i], d.memory_y[i]))
    if d.nonpositive_curvature_behavior === :ignore && iszero(v)
        d.ρ[i] = zero(eltype(d.ρ))
        if length(d.message) > 0
            d.message = replace(d.message, " i=" => " i=$i,")
            d.message = replace(d.message, "summand in" => "summands in")
        else
            d.message = "The inner products ⟨s_i,y_i⟩ ≈ 0, i=$i, ignoring summand in approximation."
        end
    elseif d.nonpositive_curvature_behavior === :byrd && real(v) <= real(d.sy_tol) * norm(M, p, d.memory_y[i])^2
        d.ρ[i] = zero(eltype(d.ρ))
        if length(d.message) > 0
            d.message = replace(d.message, " i=" => " i=$i,")
            d.message = replace(d.message, "summand from" => "summands from")
        else
            d.message = "The inner products ⟨s_i,y_i⟩ <= $(real(d.sy_tol) * norm(M, p, d.memory_y[i])^2), i=$i, removing summand from approximation."
        end
    else
        d.ρ[i] = 1 / v
    end
    return d
end

# whether `s ≠ 0` and `y` satisfy the decision rule ⟨s, y⟩ / ‖s‖² ≥ bound of the cautious update
function _cautious_condition(M::AbstractManifold, p, s, y, bound)
    s_normsq = norm(M, p, s)^2
    return s_normsq != 0 && real(inner(M, p, s, y) / s_normsq) >= bound
end

# whether `s` and `y` satisfy the curvature condition of `d`, that is, whether `fill_rho_i!`
# would keep the pair
function _curvature_condition(M::AbstractManifold, p, d::QuasiNewtonLimitedMemoryDirectionUpdate, s, y)
    v = real(inner(M, p, s, y))
    if d.nonpositive_curvature_behavior === :byrd
        return v > real(d.sy_tol) * norm(M, p, y)^2
    end
    return !iszero(v)
end

# Remove the `i`th stored pair from the approximation by setting `ρ[i]` to zero if, after its
# transport to `p`, it violates the decision rule of the cautious update with `bound`.
# A vector transport that is not isometric changes inner products and norms, so a pair can
# violate the rule after a transport even if it satisfied it when it was stored.
# Returns whether the pair was removed.
function _cautious_retest!(
        M::AbstractManifold, p, d::QuasiNewtonLimitedMemoryDirectionUpdate, i::Int, bound
    )
    iszero(d.ρ[i]) && return false
    _cautious_condition(M, p, d.memory_s[i], d.memory_y[i], bound) && return false
    d.ρ[i] = zero(eltype(d.ρ))
    return true
end

function _drop_zero_rho_vectors!(d::QuasiNewtonLimitedMemoryDirectionUpdate)
    T = eltype(d.memory_s)
    memory_size = _memory_size(d)
    new_scb = _memory_buffer(T, memory_size)
    new_ycb = _memory_buffer(T, memory_size)
    new_ρ = similar(d.ρ)
    fill!(new_ρ, 0)
    j = 1
    for i in 1:length(d.memory_s)
        if !iszero(d.ρ[i])
            push!(new_scb, d.memory_s[i])
            push!(new_ycb, d.memory_y[i])
            new_ρ[j] = d.ρ[i]
            j += 1
        end
    end
    d.memory_s = new_scb
    d.memory_y = new_ycb
    d.ρ = new_ρ
    return d
end

# Limited-memory update
# With a `cautious_bound`, as passed by `QuasiNewtonCautiousDirectionUpdate`, the transported
# pairs are also tested against the decision rule of the cautious update and removed if they
# violate it, before the newest pair is added.
function update_hessian!(
        d::QuasiNewtonLimitedMemoryDirectionUpdate{U},
        mp::AbstractManoptProblem, st::AbstractManoptSolverState, p_old, ::Int;
        cautious_bound = nothing,
    ) where {U <: InverseBFGS}
    (_memory_size(d) == 0) && return d
    # only transport the first if it does not get overwritten at the end
    start = isfull(d.memory_s) ? 2 : 1
    M = get_manifold(mp)
    p = get_iterate(st)
    reforming_required = false
    for i in start:length(d.memory_s)
        # transport all stored tangent vectors in the tangent space of the next iterate
        vector_transport_to!(
            M, d.memory_s[i], p_old, d.memory_s[i], p, d.vector_transport_method
        )
        vector_transport_to!(
            M, d.memory_y[i], p_old, d.memory_y[i], p, d.vector_transport_method
        )

        # what if division by zero happened here, setting to zero ignores this in the next step
        # pre-compute in case inner is expensive
        fill_rho_i!(M, p, d, i)
        removed = !isnothing(cautious_bound) && _cautious_retest!(M, p, d, i, cautious_bound)
        if removed || (d.nonpositive_curvature_behavior === :byrd && iszero(d.ρ[i]))
            reforming_required = true
        end
    end

    if reforming_required
        # we need to move first vectors in memory too because they most likely won't be
        # overwritten by new pairs
        if start == 2
            vector_transport_to!(
                M, d.memory_s[1], p_old, d.memory_s[1], p, d.vector_transport_method
            )
            vector_transport_to!(
                M, d.memory_y[1], p_old, d.memory_y[1], p, d.vector_transport_method
            )
            fill_rho_i!(M, p, d, 1)
            if !isnothing(cautious_bound)
                _cautious_retest!(M, p, d, 1, cautious_bound)
            end
        end
        _drop_zero_rho_vectors!(d)
    end

    # add newest
    # reuse old memory if buffer is full or allocate a copy if it is not
    if isfull(d.memory_s)
        old_sk = popfirst!(d.memory_s)
        copyto!(M, old_sk, st.sk)
        push!(d.memory_s, old_sk)
        circshift!(d.ρ, -1)
    else
        push!(d.memory_s, copy(M, st.sk))
    end
    if isfull(d.memory_y)
        old_yk = popfirst!(d.memory_y)
        copyto!(M, old_yk, st.yk)
        push!(d.memory_y, old_yk)
    else
        push!(d.memory_y, copy(M, st.yk))
    end

    fill_rho_i!(M, p, d, length(d.memory_s))

    return d
end

# all Cautious Limited Memory, with or without box constraints
function update_hessian!(
        d::QuasiNewtonCautiousDirectionUpdate{
            <:Union{QuasiNewtonLimitedMemoryDirectionUpdate, QuasiNewtonLimitedMemoryBoxDirectionUpdate},
        },
        mp::AbstractManoptProblem, st::AbstractManoptSolverState, p_old, iter,
    )
    # computing the bound used in the decision rule
    M = get_manifold(mp)
    p = get_iterate(st)
    bound = d.θ(_cautious_projected_gradient_norm!(d, mp, p_old))
    lm = _limited_memory_update(d.update)
    # in both cases the stored pairs are transported to the new tangent space, and those that
    # violate the curvature condition or, if `d.retest`, the decision rule with `bound` there
    # are removed
    cautious_bound = d.retest ? bound : nothing
    if _cautious_condition(M, p, st.sk, st.yk, bound) && _curvature_condition(M, p, lm, st.sk, st.yk)
        # the new `sk` and `yk` are added, replacing the oldest pair if the memory is full
        update_hessian!(d.update, mp, st, p_old, iter; cautious_bound = cautious_bound)
    else
        # `sk` and `yk` are not added, and the oldest pair is kept
        _transport_memory!(d.update, M, p_old, p; cautious_bound = cautious_bound)
    end
    return d
end

_limited_memory_update(d::QuasiNewtonLimitedMemoryDirectionUpdate) = d
_limited_memory_update(d::QuasiNewtonLimitedMemoryBoxDirectionUpdate) = d.qn_du

function _transport_memory!(
        d::QuasiNewtonLimitedMemoryDirectionUpdate, M::AbstractManifold, p_old, p;
        cautious_bound = nothing,
    )
    reforming_required = false
    for i in 1:length(d.memory_s)
        vector_transport_to!(M, d.memory_s[i], p_old, d.memory_s[i], p, d.vector_transport_method)
        vector_transport_to!(M, d.memory_y[i], p_old, d.memory_y[i], p, d.vector_transport_method)
        fill_rho_i!(M, p, d, i)
        removed = !isnothing(cautious_bound) && _cautious_retest!(M, p, d, i, cautious_bound)
        if removed || (d.nonpositive_curvature_behavior === :byrd && iszero(d.ρ[i]))
            reforming_required = true
        end
    end
    reforming_required && _drop_zero_rho_vectors!(d)
    return d
end
function _transport_memory!(
        d::QuasiNewtonLimitedMemoryBoxDirectionUpdate, M::AbstractManifold, p_old, p;
        kwargs...,
    )
    _transport_memory!(d.qn_du, M, p_old, p; kwargs...)
    # the inner products of the transported pairs may have changed, so the compact
    # representation of the Hessian approximation is recomputed at `p`
    update_current_scale!(M, p, d)
    return d
end

function get_cost(
        mp::AbstractManoptProblem, s::QuasiNewtonState{
            P, T, <:AbstractQuasiNewtonDirectionUpdate, <:Dict, <:StoppingCriterion, <:HagerZhangLinesearchStepsize,
        }
    ) where {P, T}

    hzls = s.stepsize
    if s.linesearch_status in (:failure_restarted, :failure_after_restart)
        # the step was rejected, so the iterate is the starting point of the line search
        return hzls.triples[1].f
    elseif hzls.last_evaluation_index === 0
        # if no evaluation was performed, we need to compute the cost
        return get_cost(mp, s.p)
    else
        # we can reuse the stored function value at the returned step from the linesearch
        return hzls.last_cost
    end
end
