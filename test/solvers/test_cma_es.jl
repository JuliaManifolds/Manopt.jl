using Manopt, ManifoldsBase, Manifolds, Test
using LinearAlgebra, Logging, Random, StableRNGs

"""
    griewank(::AbstractManifold, p)

Compute value of the [Griewank test function](https://en.wikipedia.org/wiki/Griewank_function).
"""
function griewank(::AbstractManifold, p)
    sumsq = 0.0
    prodcos = 1.0
    for (i, xi) in enumerate(p)
        sumsq += xi^2
        prodcos *= cos(xi / sqrt(i))
    end
    return 1 + sumsq / 4000 - prodcos
end

function divergent_example(::AbstractManifold, p)
    return -norm(p)
end

function poorly_conditioned_example(::AbstractManifold, p)
    return p' * [1.0e12 0; 0 -1.0e-6] * p
end

flat_example(::AbstractManifold, p) = 0.0

@testset "CMA-ES" begin
    @testset "Euclidean CMA-ES" begin
        M = Euclidean(2)

        p1 = cma_es(M, griewank, [10.0, 10.0]; σ = 10.0, rng = StableRNG(123))
        @test griewank(M, p1) < 0.1

        p1 = cma_es(M, griewank; σ = 10.0, rng = StableRNG(123))
        @test griewank(M, p1) < 0.25

        p1 = [10.0, 10.0]
        r1 = cma_es!(M, griewank, p1; σ = 10.0, rng = StableRNG(123))
        @test r1 === p1 # in-place: the passed point holds the result (best visited)
        @test griewank(M, p1) < 0.2

        o = cma_es(M, griewank, [10.0, 10.0]; return_state = true)
        @test startswith(
            Manopt.status_summary(o; context = :default),
            "# Solver state for `Manopt.jl`s Covariance Matrix Adaptation Evolutionary Strategy",
        )
        @test contains(
            Manopt.status_summary(o; context = :inline), "covariance matrix adaptation"
        )

        @testset "Callbacks" begin
            sk_record = Tuple{Symbol, Int}[]
            cb(symbol, problem, state, k) = push!(sk_record, (symbol, k))
            cma_es(
                M, griewank, [10.0, 10.0];
                callbacks = cb,
                stopping_criterion = StopAfterIteration(1),
                rng = StableRNG(123),
            )
            @test sk_record == [
                (:BeforeInit, 0),
                (:Init, 0),
                (:BeforeStop, 0),
                (:BeforeStep, 1),
                (:Step, 1),
                (:BeforeStop, 1),
                (:Stop, 1),
            ]
        end

        o_d = cma_es(
            M, divergent_example, [10.0, 10.0]; σ = 10.0, rng = StableRNG(123),
            return_state = true,
        )
        div_sc = only(get_active_stopping_criteria(o_d.stop))
        @test div_sc isa StopWhenPopulationDiverges
        @test !Manopt.indicates_convergence(div_sc)
        @test startswith(repr(div_sc), "StopWhenPopulationDiverges(")

        o_d = cma_es(
            M, poorly_conditioned_example, [10.0, 10.0];
            σ = 10.0, rng = StableRNG(123), return_state = true,
        )
        condcov_sc = only(get_active_stopping_criteria(o_d.stop))
        @test condcov_sc isa StopWhenCovarianceIllConditioned
        @test !Manopt.indicates_convergence(condcov_sc)
        @test startswith(repr(condcov_sc), "StopWhenCovarianceIllConditioned(")

        o_flat = cma_es(
            M, flat_example, [10.0, 10.0]; σ = 10.0,
            stopping_criterion = StopAfterIteration(500) | StopWhenBestCostInGenerationConstant{Float64}(5),
            rng = StableRNG(123), return_state = true,
        )
        flat_sc = only(get_active_stopping_criteria(o_flat.stop))
        @test flat_sc isa StopWhenBestCostInGenerationConstant
        @test Manopt.indicates_convergence(flat_sc)
        @test startswith(repr(flat_sc), "StopWhenBestCostInGenerationConstant(")

        o_flat = cma_es(
            M, flat_example, [10.0, 10.0]; σ = 10.0,
            stopping_criterion = StopAfterIteration(500) | StopWhenEvolutionStagnates(5, 100, 0.3),
            rng = StableRNG(123), return_state = true,
        )
        flat_sc = only(get_active_stopping_criteria(o_flat.stop))
        @test flat_sc isa StopWhenEvolutionStagnates
        @test Manopt.indicates_convergence(flat_sc)
        @test startswith(repr(flat_sc), "StopWhenEvolutionStagnates(")

        o_flat = cma_es(
            M, flat_example, [10.0, 10.0]; σ = 10.0,
            stopping_criterion = StopAfterIteration(1000) | StopWhenPopulationStronglyConcentrated(1.0e-5),
            rng = StableRNG(12), return_state = true,
        )
        flat_sc = only(get_active_stopping_criteria(o_flat.stop))
        @test flat_sc isa StopWhenPopulationStronglyConcentrated
        @test Manopt.indicates_convergence(flat_sc)
        @test startswith(repr(flat_sc), "StopWhenPopulationStronglyConcentrated(")

        o_flat = cma_es(
            M, flat_example, [10.0, 10.0]; σ = 10.0,
            stopping_criterion = StopAfterIteration(500) | StopWhenPopulationCostConcentrated(1.0e-5, 5),
            rng = StableRNG(123), return_state = true,
        )
        flat_sc = only(get_active_stopping_criteria(o_flat.stop))
        @test flat_sc isa StopWhenPopulationCostConcentrated
        @test Manopt.indicates_convergence(flat_sc)
        @test startswith(repr(flat_sc), "StopWhenPopulationCostConcentrated(")

        # test handling of negative covariance matrix eigenvalues
        neg_eig_run(; kwargs...) = cma_es(
            M, flat_example, [10.0, 10.0]; σ = 10.0,
            stopping_criterion = StopAfterIteration(10000) | StopWhenPopulationStronglyConcentrated(1.0e-14),
            rng = StableRNG(13), return_state = true, kwargs...,
        )
        # by default the warning is issued once per run
        o_flat = @test_logs (:warn, r"^Covariance matrix has nonpositive eigenvalues.*suppressed") neg_eig_run()
        flat_sc = only(get_active_stopping_criteria(o_flat.stop))
        @test flat_sc isa StopWhenPopulationStronglyConcentrated
        @test Manopt.indicates_convergence(flat_sc)
        @test startswith(repr(flat_sc), "StopWhenPopulationStronglyConcentrated(")
        st_flat = Manopt.get_state(o_flat)
        @test st_flat.warn_nonpositive_eigenvalues === :Once
        @test st_flat.nonpositive_eigenvalues_warned
        @test contains(repr(st_flat), "warn_nonpositive_eigenvalues = :Once")
        @test contains(Manopt.status_summary(st_flat), "warn_nonpositive_eigenvalues: Once")
        # a new run warns again and starts from the initial covariance matrix, not the adapted one
        @test norm(st_flat.covariance_matrix) < 1.0e-20
        Manopt.initialize_solver!(DefaultManoptProblem(M, ManifoldCostObjective(flat_example)), st_flat)
        @test !st_flat.nonpositive_eigenvalues_warned
        @test st_flat.covariance_matrix == Matrix(I, 2, 2)
        @test st_flat.last_variances == [1.0, 1.0]
        @test st_flat.covariance_matrix_cond == 1.0
        # `:Always` warns in every iteration it happens
        always_logger = Test.TestLogger(; min_level = Logging.Warn)
        with_logger(always_logger) do
            neg_eig_run(; warn_nonpositive_eigenvalues = :Always)
        end
        @test length(always_logger.logs) > 1
        @test all(l -> startswith(l.message, "Covariance matrix has nonpositive eigenvalues"), always_logger.logs)
        @test !any(l -> contains(l.message, "suppressed"), always_logger.logs)
        # `:Never` does not warn, but takes the same path
        o_no = @test_logs min_level = Logging.Warn neg_eig_run(; warn_nonpositive_eigenvalues = :Never)
        @test get_iterate(o_no) == get_iterate(o_flat)
    end
    @testset "Spherical CMA-ES" begin
        M = Sphere(2)
        p1 = cma_es(M, griewank, [0.0, 1.0, 0.0]; σ = 1.0, rng = StableRNG(123))
        @test griewank(M, p1) < 0.17
    end
    @testset "Special Stopping Criteria" begin
        sc1 = StopWhenBestCostInGenerationConstant{Float64}(10)
        sc2 = StopWhenEvolutionStagnates(1, 2, 0.5)
        @test contains(Manopt.status_summary(sc2), "not yet filled")
        # with filled histories the summary reports the two medians
        push!(sc2.best_history, 1.0); push!(sc2.best_history, 1.0)
        push!(sc2.median_history, 2.0); push!(sc2.median_history, 2.0)
        @test contains(Manopt.status_summary(sc2), "the best mean did not decrease 1.0 <= 1.0")
        @test contains(Manopt.status_summary(sc2; context = :inline), "1.0 <= 1.0 && 2.0 <= 2.0")
        sc3 = StopWhenPopulationStronglyConcentrated(0.1)
        sc4 = StopWhenPopulationCostConcentrated(0.1, 5)
        sc5 = StopWhenCovarianceIllConditioned(1.0e-5)
        sc6 = StopWhenPopulationDiverges(0.1)
        for sc in [sc1, sc2, sc3, sc4, sc5, sc6]
            @test get_reason(sc) == ""
            # Manually set is active
            sc.at_iteration = 10
            @test length(get_reason(sc)) > 0
        end
        # the two tolerances are independent, so switching one of them off is allowed
        M = Euclidean(2)
        @test Manopt.default_cma_es_stopping_criterion(M, 6; tol_fun = 0) isa StoppingCriterion
        @test Manopt.default_cma_es_stopping_criterion(M, 6; tol_x = 0) isa StoppingCriterion
        # a reused criterion starts counting from zero again
        st = Manopt.get_state(
            cma_es(
                M, flat_example, [10.0, 10.0]; σ = 10.0, rng = StableRNG(123),
                stopping_criterion = StopAfterIteration(20) | StopWhenBestCostInGenerationConstant{Float64}(5),
                return_state = true,
            )
        )
        @test startswith(repr(st), "CMAESState(M, ")
        sc7 = only(get_active_stopping_criteria(st.stop))
        @test sc7.iterations_since_change > 0
        sc7(DefaultManoptProblem(M, ManifoldCostObjective(flat_example)), st, 0)
        @test sc7.iterations_since_change == 0
        # the same for the history of the best costs
        mp_flat = DefaultManoptProblem(M, ManifoldCostObjective(flat_example))
        sc8 = StopWhenPopulationCostConcentrated(1.0e-5, 3)
        @test [sc8(mp_flat, st, k) for k in 1:3] == [false, false, true]
        sc8(mp_flat, st, 0)
        @test length(sc8.best_value_history) == 0
        # a criterion is active only once it stopped, not when its condition holds
        sc9 = StopWhenBestCostInGenerationConstant{Float64}(3)
        sc9(mp_flat, st, 0)
        for k in 1:4 # the first call records the cost, the next three count
            sc9(mp_flat, st, k)
        end
        @test sc9.iterations_since_change == 3
        @test !Manopt.is_active_stopping_criterion(sc9) # the counter reached 3, the next call fires
        @test sc9(mp_flat, st, 5)
        @test Manopt.is_active_stopping_criterion(sc9)
        @test [sc8(mp_flat, st, k) for k in 1:3] == [false, false, true]
    end
    @testset "Initial covariance matrix" begin
        M2 = Euclidean(2)
        C0 = [4.0 1.0; 1.0 2.0]
        st_from(C) = CMAESState(
            M2, [2.0, 2.0], 2, 5, 1.5, 0.1, 0.2, 0.3, 0.4, 1.0, 1.2, StopAfterIteration(1),
            C, 1.0, [0.6, 0.4, 0.0, -0.3, -0.7],
        )
        st = st_from(C0)
        # the state works on a copy
        @test st.initial_covariance_matrix == C0 && st.initial_covariance_matrix !== C0
        mp2 = DefaultManoptProblem(M2, ManifoldCostObjective((M, p) -> sum(abs2, p)))
        Manopt.initialize_solver!(mp2, st)
        @test st.covariance_matrix == C0
        @test st.deviations ≈ sqrt.(eigvals(Symmetric(C0)))
        @test st.covariance_matrix_cond ≈ cond(C0)
        # after a step the matrix is adapted, a new run starts from the given one again
        Manopt.step_solver!(mp2, st, 1)
        @test st.covariance_matrix != C0
        @test st.initial_covariance_matrix == C0
        @test startswith(repr(st), "CMAESState(M, $(st.p_m), 2, 5, ")
        @test contains(repr(st), "StopAfterIteration(1), $(C0), ")
        Manopt.initialize_solver!(mp2, st)
        @test st.covariance_matrix == C0
        # the matrix has to fit the number of coordinates and be symmetric positive definite
        @test_throws DimensionMismatch st_from(Matrix(1.0I, 3, 3))
        @test_throws ArgumentError st_from([1.0 0.0; 0.0 -1.0])
        @test_throws ArgumentError st_from([1.0 0.5; 0.0 1.0])
        # a slightly negative eigenvalue, as rounding can produce, is handled at initialization
        st1 = st_from([1.0 0.0; 0.0 1.0])
        st1.initial_covariance_matrix .= [1.0 0.0; 0.0 -1.0e-45]
        Manopt.initialize_solver!(mp2, st1)
        @test st1.deviations == [0.0, 1.0]
        @test st1.covariance_matrix_cond ≈ 1.0e45
        # `cma_es` forwards the keyword
        fq(M, p) = sum(abs2, p .- 1)
        kw = (; stopping_criterion = StopAfterIteration(20), return_state = true)
        o0 = cma_es(M2, fq, [2.0, 2.0]; rng = StableRNG(42), kw...)
        oI = cma_es(M2, fq, [2.0, 2.0]; rng = StableRNG(42), initial_covariance_matrix = I, kw...)
        oC = cma_es(M2, fq, [2.0, 2.0]; rng = StableRNG(42), initial_covariance_matrix = C0, kw...)
        @test Manopt.get_state(oC).initial_covariance_matrix == C0
        @test get_iterate(oI) == get_iterate(o0)
        @test get_iterate(oC) != get_iterate(o0)
        # multiples of the identity are accepted
        o4I = cma_es(M2, fq, [2.0, 2.0]; rng = StableRNG(42), initial_covariance_matrix = 4I, kw...)
        @test Manopt.get_state(o4I).initial_covariance_matrix == [4.0 0.0; 0.0 4.0]
        # and invalid matrices are rejected
        @test_throws DimensionMismatch cma_es(M2, fq, [2.0, 2.0]; initial_covariance_matrix = Matrix(1.0I, 3, 3))
        @test_throws ArgumentError cma_es(M2, fq, [2.0, 2.0]; initial_covariance_matrix = -I)
        # it is converted to the number type of the parameters
        oCi = cma_es(M2, fq, [2.0, 2.0]; rng = StableRNG(42), initial_covariance_matrix = [4 1; 1 2], kw...)
        @test Manopt.get_state(oCi).initial_covariance_matrix isa Matrix{Float64}
        @test get_iterate(oCi) == get_iterate(oC)
    end
    @testset "Objectives and numbers as points" begin
        M = Euclidean(2)
        p0 = [1.0, 1.0]
        # the allocating entry also takes an objective, like the in-place one
        mco = ManifoldCostObjective(griewank)
        q = cma_es(M, mco, p0; rng = StableRNG(123))
        q2 = copy(M, p0)
        cma_es!(M, mco, q2; rng = StableRNG(123))
        @test isapprox(M, q, q2)
        # and a manifold whose points are numbers works
        Mc = Circle()
        fc(N, r) = (r - 0.3)^2
        qc = cma_es(Mc, fc, 0.5; rng = StableRNG(1))
        @test qc isa Float64
        @test isapprox(Mc, qc, 0.3; atol = 1.0e-6)
        # the number types of the point and of σ are free
        fq(M, p) = sum(abs2, p .- 1)
        kw = (; stopping_criterion = StopAfterIteration(20))
        q64 = cma_es(M, fq, [2.0, 2.0]; rng = StableRNG(42), kw...)
        q32 = cma_es(M, fq, Float32[2.0, 2.0]; rng = StableRNG(42), kw...)
        @test q32 isa Vector{Float32}
        @test q32 ≈ q64
        @test cma_es(M, fq, [2.0, 2.0]; σ = 1.0f0, rng = StableRNG(42), kw...) == q64
        @test cma_es(M, fq, [2.0, 2.0]; σ = 1, rng = StableRNG(42), kw...) == q64
    end
end
