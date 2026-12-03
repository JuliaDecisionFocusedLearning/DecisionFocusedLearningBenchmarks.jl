# Parametric anticipative solver of the multistage decomposition step (paper, eq. 13):
#
#     max  reward(y_{t:T}, ξ) + κ Σ_{τ=0}^{H−1} ⟨Θ_τ, g_τ(y_{t+τ})⟩
#
# on ONE scenario, from the state of the environment. The MILP is the one of
# `anticipative_solver` (same constraint builders, same objective), plus one penalty per
# stage instead of one on the first decision only. `anticipative_solver` itself is left
# untouched: the single-stage framework keeps calling it.

"""
$TYPEDSIGNATURES

`g_τ` of a stage as JuMP expressions of the decision `y` (and of the stock `s` before the
decision): the same encoding as `g_model` (staircase `z[i, j] = 1` iff `j ≤ s[i] + y[i]`),
but with ANONYMOUS variables, so that one model can hold one block per stage (`g_model`
registers `z_eta`, which can only exist once in a model).

`⟨Θ, g⟩` equals the objective of [`replenishment_problem`](@ref) in the context of the stage,
i.e. `⟨Θ, g(y; state, parametrization)⟩` ([`g`](@ref)).
"""
function _stage_g_model(m, N::Int, ub::AbstractVector{<:Integer}, y, s, p::EtaParametrization)
    p isa NoEta && return AffExpr[1.0 * y[i] for i in 1:N]
    z = @variable(m, [i in 1:N, j in 1:ub[i]], Bin)
    @constraint(m, [i in 1:N], sum(z[i, j] for j in 1:ub[i]) == s[i] + y[i])
    @constraint(m, [i in 1:N, j in 1:(ub[i] - 1)], z[i, j] >= z[i, j + 1])
    η = if p isa SlopeEta
        # −Σ_j j·z_j = −x(x+1)/2, the single slope of the item
        AffExpr[-sum(j * z[i, j] for j in 1:ub[i]; init=zero(AffExpr)) for i in 1:N]
    else
        v = Vector{AffExpr}(undef, sum(ub))
        row = 1
        for i in 1:N
            for k in 1:ub[i]
                # number of filled levels j ≥ k = max(0, s + y − k + 1)
                v[row + k - 1] = -sum(z[i, j] for j in k:ub[i])
            end
            row += ub[i]
        end
        v
    end
    return vcat(AffExpr[1.0 * y[i] for i in 1:N], η)
end

"""
$TYPEDSIGNATURES

Solve the lookahead problem from the current state of `env` on `scenario`, every stage
penalized by its own score (paper, eq. 13):

    max  reward(y_{t:T}, scenario) + κ Σ_τ ⟨Θs[τ + 1], g_τ(y_{t+τ})⟩

`Θs` holds one vector per stage `τ = 0..H−1` (`H = T − t + 1`); `g_τ` is the one of the
[`MultistageMaximizer`](@ref) with the same parametrizations: on the post-decision stock at
`τ = 0` (`parametrization`), on the order quantity at `τ ≥ 1` (`future_parametrization`).
`Θs = nothing` solves the plain anticipative problem.

Returns `nothing` when no feasible point is found (time limit), otherwise a named tuple:
- `y`: the decisions, `H × N`, row `τ + 1` = stage `τ`
- `stock`: the virtual stock, `(H + 1) × N`, row 1 = the stock of `state`
- `reward`: reward of the remaining epochs, recomputed from the rounded trajectory as the
  environment computes it (compared with the solver's base objective, see below)
- `penalty`: `Σ_τ ⟨Θ_τ, g_τ(y_τ)⟩` at the solution (without `κ`)
- `objective`: the objective of the solver, `≈ reward + κ penalty`

The environment is not reset nor mutated; the scenario is read from epoch `t` on.
"""
function multistage_anticipative_solver(
    env::Environment,
    scenario::Scenario=env.scenario;
    Θs=nothing,
    κ::Real=1.0,
    parametrization::EtaParametrization=PiecewiseConstantEta(),
    future_parametrization::EtaParametrization=parametrization,
    model_builder=highs_model,
    mip_gap::Real=0.0,
    time_limit::Union{Real,Nothing}=nothing,
    warm_start::Bool=(!isnothing(time_limit)),
    verbose::Bool=false,
)
    @assert !is_terminated(env)
    state = env.state
    t = current_epoch(env)
    N = item_count(env)
    T = max_steps(env) - t + 1          # number of stages H
    n_customers = nb_customers(scenario)[t:end]
    q = quotas(env)[t:end, :]
    s0 = stock(env)
    bigM_s = compute_bigM_sales(env, scenario)
    bigM_ps = compute_bigM_physical_stock(env, scenario)

    m = model_builder()
    verbose || set_silent(m)
    set_attribute(m, MOI.RelativeGapTolerance(), Float64(mip_gap))
    isnothing(time_limit) || set_attribute(m, MOI.TimeLimitSec(), Float64(time_limit))

    ## Variables and constraints: the model of `anticipative_solver`
    @variable(m, y[1:T, 1:N] >= 0, Int)
    @variable(m, s[1:(T + 1), 1:N] >= 0, Int)
    @variable(m, α[i in 1:(N + 1), e in 1:T, k in 1:n_customers[e]], Bin)
    @variable(m, v[1:(T + 1), 1:N] >= 0, Int)
    @variable(m, z[i in 1:N, e in 2:(T + 1)], Bin)
    use_stock_bounds = !iszero(over_stock_bound_cost(env))
    if use_stock_bounds
        @variable(m, s_min[1:T] >= 0, Int)
        @variable(m, s_sup[1:T] >= 0, Int)
    else
        s_min = Float64[]
        s_sup = Float64[]
    end
    stock_constraints!(m, y, s, α, T, N, n_customers, s0)
    customer_constraints!(m, α, T, N, n_customers)
    sales_order_constraints!(
        m, y, s, α, T, N, n_customers, scenario.utilities[t:end], bigM_s
    )
    quota_constraints!(m, y, T, N, constraints_matrix(env), q)
    physical_stock_constraints!(
        m, y, α, v, z, T, N, delivery_delay(env), s0, n_customers, bigM_ps;
        pending=pending_arrivals(state, T, delivery_delay(env)),
    )
    use_stock_bounds &&
        stock_bounds_constraints!(m, v, T, N, s_min, s_sup, stock_inf(env), stock_sup(env))
    objective = compute_objective(y, s, α, v, T, s_min, s_sup, env, n_customers)

    ## One penalty per stage
    penalty = zero(AffExpr)
    if !isnothing(Θs)
        length(Θs) == T || throw(
            DimensionMismatch(
                "one score vector per stage: $T stages from epoch $t, got $(length(Θs))"
            ),
        )
        for τ in 0:(T - 1)
            Θ = Θs[τ + 1]
            if !all(isfinite, Θ) || maximum(abs, Θ; init=0.0) > 1e12
                @warn "Multistage parametric solver: Θ out of scale" stage = τ max_abs_theta = maximum(
                    abs, Θ; init=0.0
                ) nonfinite_theta = count(!isfinite, Θ) epoch = t maxlog = 10
            end
            p = iszero(τ) ? parametrization : future_parametrization
            # stage 0 reads the stock of `state` (s[1, :] is fixed to it), the stages τ ≥ 1
            # the order alone, in a zero-stock context (see `order_stage_state`)
            ub, s_before = if iszero(τ)
                ub_per_item(state), s[1, :]
            else
                max_quotas(env)[t + τ, :], zeros(Int, N)
            end
            gτ = _stage_g_model(m, N, ub, y[τ + 1, :], s_before, p)
            length(Θ) == length(gτ) || throw(
                DimensionMismatch(
                    "Θ of stage $τ is of length $(length(Θ)) instead of $(length(gτ)) " *
                    "for $(p) : the model and the solver do not use the same " *
                    "parametrizations of η.",
                ),
            )
            add_to_expression!(penalty, dot(Θ, gτ))
        end
        objective += κ * penalty
    end
    @objective(m, Max, objective)

    if warm_start
        for τ in 1:T, i in 1:N
            set_start_value(y[τ, i], 0)   # ordering nothing is always feasible
        end
    end

    optimize!(m)
    if primal_status(m) != MOI.FEASIBLE_POINT
        @warn "Multistage parametric solver: no feasible point found." epoch = t maxlog = 10
        return nothing
    end
    obj_val = objective_value(m)
    penalty_val = isnothing(Θs) ? 0.0 : value(penalty)

    s_val = round.(Int, value.(s))
    y_val = round.(Int, value.(y))
    sales = zeros(Int, T, N)
    for τ in 1:T, i in 1:N
        sales[τ, i] = sum(round(Int, value(α[i, τ, k])) for k in 1:n_customers[τ]; init=0)
    end
    # Reward of the remaining epochs as the environment computes it, on the whole history
    # of the episode minus the epochs already played (as `solver_variable_to_dataset`)
    s0_episode = stock_ini(state)
    reward =
        compute_total_cost(
            env.config,
            s0_episode,
            vcat(stock_history(state), s_val[2:(T + 1), :]),
            vcat(replenishment_history(state), y_val),
            vcat(sales_history(state), sales);
            terminal=true,
        ) - compute_total_cost(
            env.config,
            s0_episode,
            stock_history(state),
            replenishment_history(state),
            sales_history(state);
            terminal=false,
        )
    base = obj_val - κ * penalty_val
    if !isapprox(base, reward; atol=1e-3, rtol=1e-3)
        @warn "Multistage parametric solver: solver objective and recomputed reward disagree (numerical instability likely) — trajectory kept as is" base reward epoch = t mip_gap maxlog = 20
    end
    return (; y=y_val, stock=s_val, reward, penalty=penalty_val, objective=obj_val)
end

"""
$TYPEDEF

Callable wrapping [`multistage_anticipative_solver`](@ref) with fixed solver settings and
parametrizations, returned by [`generate_multistage_parametric_anticipative_solver`](@ref).
Called as `solver(Θs, scenario, env; κ=1.0)`, it returns the decisions `H × N` (row
`τ + 1` = stage `τ`), or `nothing` when no feasible point is found.

# Fields
$TYPEDFIELDS
"""
struct MultistageParametricAnticipativeSolverCall{M,P0<:EtaParametrization,P1<:EtaParametrization}
    model_builder::M
    "relative MIP gap tolerance"
    mip_gap::Float64
    "solver time limit in seconds, `nothing` to solve to optimality"
    time_limit::Union{Float64,Nothing}
    "parametrization of stage 0 — the one of the policy's layer"
    parametrization::P0
    "parametrization of the stages τ ≥ 1 (order quantity)"
    future_parametrization::P1
end

function (s::MultistageParametricAnticipativeSolverCall)(
    Θs, scenario::Scenario, env::Environment; κ::Real=1.0, kwargs...
)
    sol = multistage_anticipative_solver(
        env,
        scenario;
        Θs,
        κ,
        parametrization=s.parametrization,
        future_parametrization=s.future_parametrization,
        model_builder=s.model_builder,
        mip_gap=s.mip_gap,
        time_limit=s.time_limit,
        kwargs...,
    )
    return isnothing(sol) ? nothing : sol.y
end

function (s::MultistageParametricAnticipativeSolverCall)(
    Θs, scenario::Scenario, env::Utils.SeededEnvironment; kwargs...
)
    return s(Θs, scenario, env.env; kwargs...)
end

"""
$TYPEDSIGNATURES

Parametric anticipative solver of the multistage decomposition step, see
[`multistage_anticipative_solver`](@ref). The parametrizations MUST be those of the
[`MultistageMaximizer`](@ref) and of the statistical model producing the scores.
"""
function generate_multistage_parametric_anticipative_solver(
    ::DynamicReplenishmentBenchmark;
    model_builder=highs_model,
    mip_gap::Real=0.0,
    time_limit::Union{Real,Nothing}=nothing,
    parametrization::EtaParametrization=PiecewiseConstantEta(),
    future_parametrization::EtaParametrization=parametrization,
)
    return MultistageParametricAnticipativeSolverCall(
        model_builder,
        Float64(mip_gap),
        isnothing(time_limit) ? nothing : Float64(time_limit),
        parametrization,
        future_parametrization,
    )
end
