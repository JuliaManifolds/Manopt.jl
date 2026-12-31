using LineSearches
using Manifolds, Manopt
using Test

@testset "LineSearches.jl compatibility" begin
    p = [1.0, 100.0]
    function rosenbrock(::AbstractManifold, x)
        val = zero(eltype(x))
        for i in 1:(length(x) - 1)
            val += (p[1] - x[i])^2 + p[2] * (x[i + 1] - x[i]^2)^2
        end
        return val
    end
    function rosenbrock_grad!(M::AbstractManifold, storage, x)
        storage .= 0.0
        for i in 1:(length(x) - 1)
            storage[i] += -2.0 * (p[1] - x[i]) - 4.0 * p[2] * (x[i + 1] - x[i]^2) * x[i]
            storage[i + 1] += 2.0 * p[2] * (x[i + 1] - x[i]^2)
        end
        project!(M, storage, x, storage)
        return storage
    end

    n_dims = 5
    M = Manifolds.Sphere(n_dims - 1)
    x0 = vcat(zeros(n_dims - 1), 1.0)
    ls_hz = Manopt.LineSearchesStepsize(M, LineSearches.HagerZhang())
    x_opt = quasi_Newton(
        M, rosenbrock, rosenbrock_grad!, x0;
        stepsize = ls_hz, debug = [],
        evaluation = InplaceEvaluation(),
        stopping_criterion = StopAfterIteration(1000) | StopWhenGradientNormLess(1.0e-6),
        return_state = true,
    )

    # the run stops on the gradient norm, so assert that rather than a recorded cost
    @test has_converged(x_opt)
    @test norm(M, get_iterate(x_opt), get_gradient(x_opt)) < 1.0e-6
    @test rosenbrock(M, get_iterate(x_opt)) < rosenbrock(M, x0)
    @test startswith(sprint(show, ls_hz), "LineSearchesStepsize(HagerZhang")
    @test startswith(Manopt.status_summary(ls_hz), "A line search step size wrapper for LineSearches.jl")

    # make sure get_last_stepsize works
    mgo = ManifoldGradientObjective(
        rosenbrock, rosenbrock_grad!; evaluation = InplaceEvaluation()
    )
    mp = DefaultManoptProblem(M, mgo)
    @test get_last_stepsize(mp, x_opt, 1) > 0.0
    @test get_last_stepsize(mp, x_opt, 1) == ls_hz.last_stepsize

    # a search direction that is not finite makes the line search throw
    @test_throws LineSearchException ls_hz(mp, x_opt, 1, NaN * zero_vector(M, x0))

    # an error from the cost function is passed on unchanged
    function rosenbrock_throw(::AbstractManifold, x)
        return error("test exception")
    end
    mgo_throw = Manopt.ManifoldGradientObjective(
        rosenbrock_throw, rosenbrock_grad!; evaluation = InplaceEvaluation()
    )
    mp_throw = DefaultManoptProblem(M, mgo_throw)
    st_qn = QuasiNewtonState(M; p = x0)
    initialize_solver!(mp, st_qn)
    ls_mt = Manopt.LineSearchesStepsize(M, LineSearches.MoreThuente())
    @test_throws ErrorException ls_mt(mp_throw, st_qn, 1; fp = rosenbrock(M, x0))

    # test max stepsize limit enforcement
    @test ls_hz(mp, st_qn, 1, [1.0, 2.0, 3.0, 4.0, 0.0]; stop_when_stepsize_exceeds = 0.1) == 0.1

    @testset "max stepsize limit setting" begin
        lss = [
            LineSearches.MoreThuente(),
            LineSearches.HagerZhang(),
        ]
        for ls in lss
            nls = Manopt.linesearches_set_max_alpha(ls, 0.5)
            @test Manopt.linesearches_get_max_alpha(nls) == 0.5
            nls2 = Manopt.linesearches_set_max_alpha(ls, Inf)
            @test Manopt.linesearches_get_max_alpha(nls2) == Inf
        end
        # `BackTracking` and `Static` don't have a built-in maximum step size, and they never exceed the initial step size
        st_box = QuasiNewtonState(M; p = x0)
        initialize_solver!(mp, st_box)
        for ls in (LineSearches.BackTracking(), LineSearches.Static())
            @test Manopt.linesearches_get_max_alpha(ls) == Inf
            @test Manopt.linesearches_set_max_alpha(ls, 0.5) === ls
            lss = Manopt.LineSearchesStepsize(M, ls)
            X = -get_gradient(st_box)
            @test 0 < lss(mp, st_box, 1, X; stop_when_stepsize_exceeds = 1.0e-3) <= 1.0e-3
        end
        box = Hyperrectangle(zeros(2), ones(2))
        for ls in (LineSearches.BackTracking(), LineSearches.HagerZhang(), LineSearches.MoreThuente())
            q = quasi_Newton(
                box, (M, p) -> sum(abs2, p - [0.5, 2.0]), (M, p) -> 2 * (p - [0.5, 2.0]), zeros(2);
                stepsize = Manopt.LineSearchesStepsize(box, ls),
            )
            @test isapprox(q, [0.5, 1.0]; atol = 1.0e-6)
        end
    end
end
