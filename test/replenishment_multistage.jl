# Multistage coordination on the dynamic replenishment benchmark (DynamicReplenishment/
# multistage/). Small instance: every MILP solves in milliseconds.

using Flux: Flux
using LinearAlgebra: dot
using Random: Xoshiro

const DRMS = DecisionFocusedLearningBenchmarks.DynamicReplenishment
const MS_PARAMETRIZATIONS = (DRMS.PiecewiseConstantEta(), DRMS.SlopeEta(), DRMS.NoEta())

ms_bench() = DynamicReplenishmentBenchmark(;
    N=3, λ=4, d=2, max_steps=4, stock_sup=8, ub_same_item=4, delivery_delay=2, seed=0
)

# An environment moved to epoch `t` by ordering one unit of each item at every epoch
function ms_env_at(b, t; seed=1)
    env = DRMS.Environment(b, Xoshiro(seed))
    rng = Xoshiro(seed + 100)
    for _ in 1:(t - 1)
        y = min.(ones(Int, DRMS.item_count(b)), DRMS.max_quotas(b)[DRMS.current_epoch(env), :])
        step!(env, y, rng)
    end
    return env
end

# A random score of the right length for each stage of the layer
function ms_random_scores(mm, state, rng)
    return [
        randn(rng, DRMS.stage_theta_length(mm, s, τ - 1)) for
        (τ, s) in enumerate(DRMS.stage_states(state))
    ]
end

@testset "DynamicReplenishment multistage - stage contexts" begin
    b = ms_bench()
    env = ms_env_at(b, 2)
    state = env.state
    @test DRMS.nb_stages(state) == 3
    @test DRMS.stage_state(state, 0) === state
    for τ in 1:2
        sτ = DRMS.stage_state(state, τ)
        @test DRMS.current_epoch(sτ) == 2 + τ
        @test DRMS.stock(sτ) == zeros(Int, 3)
        @test DRMS.ub_per_item(sτ) == DRMS.max_quotas(b)[2 + τ, :]
    end
    @test_throws ArgumentError DRMS.stage_state(state, 3)
    @test length(DRMS.stage_states(state)) == 3
end

@testset "DynamicReplenishment multistage - layer" begin
    b = ms_bench()
    env = ms_env_at(b, 2)
    state = env.state
    rng = Xoshiro(3)
    for p in MS_PARAMETRIZATIONS
        mm = DRMS.generate_multistage_maximizer(b; parametrization=p)
        Θs = ms_random_scores(mm, state, rng)
        ys = mm(Θs; state)
        @test length(ys) == 3
        # stage 0 is the single-stage layer, the one played at inference
        @test ys[1] == generate_maximizer(b; parametrization=p)(Θs[1]; state)
        @test ys[1] == DRMS.first_stage_maximizer(mm)(Θs[1]; state)
        for (k, sτ) in enumerate(DRMS.stage_states(state))
            τ = k - 1
            @test DRMS.is_feasible(sτ, ys[k])
            # g of the stage reproduces its objective: the solution beats ordering nothing
            gy = DRMS.stage_g(mm, ys[k], sτ, τ)
            @test length(gy) == length(Θs[k])
            @test dot(Θs[k], gy) >= dot(Θs[k], DRMS.stage_g(mm, zeros(Int, 3), sτ, τ)) - 1e-8
        end
    end
    @test_throws DimensionMismatch DRMS.generate_multistage_maximizer(b)(
        [randn(3)]; state=state
    )
end

@testset "DynamicReplenishment multistage - anticipative solver without scores" begin
    b = ms_bench()
    for t in (1, 3)
        env = ms_env_at(b, t)
        obj, _ = DRMS.anticipative_solver(env, Xoshiro(0), env.scenario; reset_env=false)
        sol = DRMS.multistage_anticipative_solver(env, env.scenario)
        @test isapprox(sol.reward, obj; atol=1e-5)
        @test isapprox(sol.objective, obj; atol=1e-5)
        @test size(sol.y) == (DRMS.nb_stages(env.state), 3)
        @test sol.penalty == 0
    end
end

# The decomposition step of single-stage coordination is the multistage one with zero
# scores on the stages τ ≥ 1: same optimum as the current parametric solver.
@testset "DynamicReplenishment multistage - zero future scores = two-stage solver" begin
    b = ms_bench()
    rng = Xoshiro(5)
    for p in MS_PARAMETRIZATIONS, t in (1, 2)
        env = ms_env_at(b, t)
        state = env.state
        mm = DRMS.generate_multistage_maximizer(b; parametrization=p)
        Θs = ms_random_scores(mm, state, rng)
        for k in 2:length(Θs)
            Θs[k] .= 0
        end
        κ = 1.7
        obj2, traj2 = DRMS.anticipative_solver(
            env, Xoshiro(0), env.scenario; reset_env=false, θ=Θs[1], κ, parametrization=p
        )
        sol = DRMS.multistage_anticipative_solver(env, env.scenario; Θs, κ, parametrization=p)
        @test isapprox(sol.objective, obj2; atol=1e-5, rtol=1e-6)
        @test isapprox(
            sol.penalty, dot(Θs[1], DRMS.g(sol.y[1, :]; state, parametrization=p)); atol=1e-6
        )
    end
end

@testset "DynamicReplenishment multistage - penalty is Σ_τ ⟨Θ_τ, g_τ(y_τ)⟩" begin
    b = ms_bench()
    rng = Xoshiro(7)
    for p in MS_PARAMETRIZATIONS, fp in MS_PARAMETRIZATIONS
        env = ms_env_at(b, 1)
        state = env.state
        mm = DRMS.generate_multistage_maximizer(b; parametrization=p, future_parametrization=fp)
        Θs = ms_random_scores(mm, state, rng)
        κ = 0.8
        solver = DRMS.generate_multistage_parametric_anticipative_solver(
            b; parametrization=p, future_parametrization=fp
        )
        sol = DRMS.multistage_anticipative_solver(
            env, env.scenario; Θs, κ, parametrization=p, future_parametrization=fp
        )
        states = DRMS.stage_states(state)
        recomputed = sum(
            dot(Θs[k], DRMS.stage_g(mm, sol.y[k, :], states[k], k - 1)) for k in eachindex(Θs)
        )
        @test isapprox(sol.penalty, recomputed; atol=1e-6)
        @test isapprox(sol.objective, sol.reward + κ * sol.penalty; atol=1e-4, rtol=1e-6)
        # every stage decision is feasible for the layer of its stage
        for (k, sτ) in enumerate(states)
            @test DRMS.is_feasible(sτ, sol.y[k, :])
        end
        @test solver(Θs, env.scenario, env; κ) == sol.y
        @test_throws DimensionMismatch solver(Θs[1:2], env.scenario, env; κ)
    end
end

@testset "DynamicReplenishment multistage - noise features" begin
    b = ms_bench()
    env = ms_env_at(b, 2)
    state = env.state
    sc = env.scenario
    noise = DRMS.multistage_noise(state, sc)
    @test size(noise) == (DRMS.NB_NOISE_FEATURES, 3, 2)
    for τ in 1:2
        F = noise[:, :, τ]
        customers = sc.utilities[2 + τ - 1]
        n = length(customers)
        @test all(F[1, :] .== n)
        @test sum(F[3, :]) + F[2, 1] == n          # first choices + no purchase
        @test all(F[5, :] .>= F[3, :])             # accepting i ⊇ preferring i
        @test F[4, :] ≈ F[3, :] .* DRMS.prices(b)
        @test F[7, :] == DRMS.max_quotas(b)[2 + τ, :]
        @test all(F[8, :] .== DRMS.max_steps(b) - (2 + τ))
    end
    @test size(DRMS.multistage_noise(ms_env_at(b, 4).state, sc), 3) == 0
    inputs = DRMS.multistage_inputs(state, sc)
    @test inputs.next_ub == [DRMS.max_quotas(b)[3, :], DRMS.max_quotas(b)[4, :]]
    # order levels (i, k) grouped by item, features [k; ub_i − k]
    ub1 = inputs.next_ub[1]
    @test inputs.next_level_items[1] == reduce(vcat, [fill(i, ub1[i]) for i in 1:3])
    @test size(inputs.next_levels[1]) == (2, sum(ub1))
    @test inputs.next_levels[1][:, 1] == Float32[1, ub1[1] - 1]
end

@testset "DynamicReplenishment multistage - causal transformer" begin
    b = ms_bench()
    for p in MS_PARAMETRIZATIONS, fp in (DRMS.PiecewiseConstantEta(), DRMS.NoEta())
        model = DRMS.generate_multistage_statistical_model(
            b; seed=0, d=8, nheads=2, nblocks=1, parametrization=p, future_parametrization=fp
        )
        mm = DRMS.generate_multistage_maximizer(b; parametrization=p, future_parametrization=fp)
        env = ms_env_at(b, 1)
        x, state = observe(env)
        inputs = DRMS.multistage_inputs(state, env.scenario)
        Θs = model(x, inputs)
        states = DRMS.stage_states(state)
        @test length(Θs) == DRMS.nb_stages(state)
        @test [length(Θ) for Θ in Θs] ==
            [DRMS.stage_theta_length(mm, s, k - 1) for (k, s) in enumerate(states)]
        @test all(all(isfinite, Θ) for Θ in Θs)
        # inference: Θ_0 alone, without noise, is the stage 0 of the full sequence
        @test model(x) ≈ Θs[1]
        # the layer and the parametric solver accept the scores
        @test length(mm(Θs; state)) == length(Θs)
        @test !isnothing(DRMS.multistage_anticipative_solver(
            env, env.scenario; Θs, parametrization=p, future_parametrization=fp
        ))
        # causality: the noise of token 2 only moves the stages τ ≥ 2
        noisy = deepcopy(inputs)
        noisy.noise[:, :, 2] .+= 5
        Θs2 = model(x, noisy)
        @test Θs2[1] ≈ Θs[1]
        @test Θs2[2] ≈ Θs[2]
        @test !(Θs2[3][1:3] ≈ Θs[3][1:3])
        # gradients reach the positional encodings and the noise embedding
        grads = Flux.gradient(m -> sum(sum, m(x, inputs)), model)[1]
        @test !isnothing(grads.positions) && any(!iszero, grads.positions)
        @test !isnothing(grads.noise_embedding)
    end
    # warm start on a single-stage model: Θ_0 is its score, and training can move away from it
    for p in MS_PARAMETRIZATIONS
        sil = generate_statistical_model(b; seed=1, parametrization=p)
        scale = 1 .+ rand(Xoshiro(2), Float32, DRMS.stock_features_size(b) + 1)
        scale[end] = 1
        model = DRMS.generate_multistage_statistical_model(
            b; seed=0, d=8, nheads=2, nblocks=1, parametrization=p, x_scale=scale,
            init_model=sil,
        )
        env = ms_env_at(b, 2)
        x, state = observe(env)
        @test model(x) ≈ sil(x ./ scale)
        inputs = DRMS.multistage_inputs(state, env.scenario)
        grads = Flux.gradient(m -> sum(sum, m(x, inputs)), model)[1]
        @test any(!iszero, grads.θ_head.weight)
    end
    @test_throws ArgumentError DRMS.generate_multistage_statistical_model(
        b; parametrization=DRMS.NoEta(), init_model=generate_statistical_model(b)
    )
    # last epoch: a single stage, the single-stage layer
    model = DRMS.generate_multistage_statistical_model(b; seed=0, d=8, nheads=2, nblocks=1)
    env = ms_env_at(b, 4)
    x, state = observe(env)
    Θs = model(x, DRMS.multistage_inputs(state, env.scenario))
    @test length(Θs) == 1
    @test model(x) ≈ Θs[1]
end
