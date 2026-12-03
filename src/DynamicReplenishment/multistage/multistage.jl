# =============================================================================
# Multi-stage coordination (draft « Learning Coordinated Policies for Combinatorial
# MDPs », Section 5) on the dynamic replenishment problem.
#
# The single-stage framework (two-stage coordination, i.e. the current mirror descent) only
# penalizes the FIRST decision of the parametric anticipative problem:
#
#     max  reward(y_{t:T}, ξ) + κ ⟨Θ, g(y_t)⟩                       (anticipative_solver.jl)
#
# Here every stage of the lookahead problem from `state` (epochs t..T, H = T − t + 1 stages)
# carries its own score, produced by a causal model that only sees the information available
# at that stage:
#
#     max  reward(y_{t:T}, ξ) + κ Σ_τ ⟨Θ_τ, g_τ(y_{t+τ})⟩,   Θ_τ = φ_w(s, ξ_{1:τ})
#
# and the CO layer is the sum over stages, `max Σ_τ ⟨Θ_τ, g_τ(y_τ)⟩`, which decomposes into
# one single-stage layer per stage as long as the feasible set and `g_τ` of a stage do not
# depend on the endogenous stock (paper, Remark 2).
#
# ⚠️ What changes with respect to the single-stage layer, and why
#
# The η block of the current layer is read on the POST-DECISION STOCK x = s + y, with
# `ub = stock + max_quotas`. At a stage τ ≥ 1 the stock s_τ depends on the earlier decisions:
# a layer reading it no longer decomposes over the stages, and the joint maximization lets
# y_τ depend on the future noise (paper, Remark 2, first limit). So:
#
#   - stage 0 keeps EXACTLY the current layer (`replenishment_problem` on the real state, the
#     run's parametrization): the policy deployed at inference is the current maximizer;
#   - every stage τ ≥ 1 reads η on the ORDER QUANTITY y_τ. It is the single-stage layer of a
#     ZERO-STOCK state at epoch t + τ ([`order_stage_state`](@ref)), whose feasible set (the
#     quotas of the epoch) and `g` only depend on the epoch. With `full`, every integer order
#     stays representable; `none` gives the linear layer `Σ_τ θ_τᵀ y_τ`. Its parametrization
#     (`future_parametrization`) is chosen separately from the one of stage 0.
#
# This folder is ADDITIVE. Nothing of the single-stage framework (maximizer.jl,
# anticipative_solver.jl, features.jl, statistical_model.jl) is modified or called with
# other arguments: two-stage mirror descent runs exactly as before.
#
# Files:
#   multistage.jl          stage contexts and the multistage layer (this file)
#   anticipative_solver.jl parametric anticipative solver penalizing every stage (eq. 13)
#   noise_features.jl      features of the observed customers (the noise tokens)
#   transformer.jl         causal transformer Θ_τ = φ_w(s, ξ_{1:τ}) (eq. 9)
# =============================================================================

"""
$TYPEDSIGNATURES

Number of stages of the lookahead problem from `state`: the epochs `t..T` that remain
(`H = T − t + 1`). Stage `τ` is the epoch `t + τ`.
"""
nb_stages(state::DRPState) = max_steps(state.config) - current_epoch(state) + 1

"""
$TYPEDSIGNATURES

Context of the CO layer at a stage `τ ≥ 1` of the lookahead problem, at epoch `epoch`: a
`DRPState` with ZERO stock and `ub_per_item = max_quotas[epoch, :]`.

It is not a reachable state, only what the single-stage layer reads: the epoch (for the
quotas), the stock (zero) and `ub`. Plugged into [`replenishment_problem`](@ref) and
[`g`](@ref), it turns the post-decision stock `x = s + y` into the order quantity `y`, so the
layer of the stage only depends on the epoch — see the header of `multistage.jl`. Its
histories are empty: never compute features on it.
"""
function order_stage_state(config::DynamicReplenishmentBenchmark, epoch::Int)
    1 <= epoch <= max_steps(config) ||
        throw(ArgumentError("epoch $epoch outside 1:$(max_steps(config))"))
    N = item_count(config)
    return DRPState{typeof(config)}(
        config,
        epoch,
        zeros(Int, N),
        zeros(Int, N),
        zeros(Int, 1, N),
        zeros(Int, 0, N),
        zeros(Int, 0, N),
        Int[],
        max_quotas(config)[epoch, :],
    )
end

"""
$TYPEDSIGNATURES

Context of the layer at stage `τ` of the lookahead problem from `state`: `state` itself at
`τ = 0`, the zero-stock [`order_stage_state`](@ref) of epoch `t + τ` otherwise.
"""
function stage_state(state::DRPState, τ::Int)
    0 <= τ < nb_stages(state) ||
        throw(ArgumentError("stage $τ outside 0:$(nb_stages(state) - 1)"))
    return iszero(τ) ? state : order_stage_state(state.config, current_epoch(state) + τ)
end

"""
$TYPEDSIGNATURES

Contexts of the `nb_stages(state)` stages, `τ = 0..H−1` (index `τ + 1`).
"""
stage_states(state::DRPState) = [stage_state(state, τ) for τ in 0:(nb_stages(state) - 1)]

"""
$TYPEDEF

Multistage CO layer `max_{y_0..y_{H−1}} Σ_τ ⟨Θ_τ, g_τ(y_τ)⟩` (paper, eq. 10). It decomposes
over the stages: stage `τ` is the single-stage layer ([`replenishment_problem`](@ref)) in the
context [`stage_state`](@ref)`(state, τ)`, with `parametrization` at `τ = 0` and
`future_parametrization` at `τ ≥ 1`.

Called as `m(Θs; state)` with one score vector per stage, it returns one decision per stage.
The decision of stage 0, the only one played, is exactly the one of
`generate_maximizer(b; model_builder, parametrization)` (see [`first_stage_maximizer`](@ref)).

# Fields
$TYPEDFIELDS
"""
struct MultistageMaximizer{M,P0<:EtaParametrization,P1<:EtaParametrization}
    "JuMP model builder of the single-stage problems"
    model_builder::M
    "parametrization of the η block at stage 0 (post-decision stock), as the current layer"
    parametrization::P0
    "parametrization of the η block at the stages τ ≥ 1 (order quantity)"
    future_parametrization::P1
end

"""
$TYPEDSIGNATURES

Multistage layer of the benchmark, see [`MultistageMaximizer`](@ref).
`future_parametrization` defaults to `parametrization`, read on the order quantity.
"""
function generate_multistage_maximizer(
    ::DynamicReplenishmentBenchmark;
    model_builder=highs_model,
    parametrization::EtaParametrization=PiecewiseConstantEta(),
    future_parametrization::EtaParametrization=parametrization,
)
    return MultistageMaximizer(model_builder, parametrization, future_parametrization)
end

"""
$TYPEDSIGNATURES

Parametrization of the η block at stage `τ`.
"""
function stage_parametrization(m::MultistageMaximizer, τ::Int)
    return iszero(τ) ? m.parametrization : m.future_parametrization
end

"""
$TYPEDSIGNATURES

Length of `Θ_τ` in the context `sstate` of stage `τ`: `N + nb_eta`.
"""
function stage_theta_length(m::MultistageMaximizer, sstate::DRPState, τ::Int)
    return item_count(sstate.config) + nb_eta(stage_parametrization(m, τ), ub_per_item(sstate))
end

"""
$TYPEDSIGNATURES

Decision of the layer at stage `τ`, in its context `sstate = stage_state(state, τ)`.
"""
function stage_decision(m::MultistageMaximizer, Θ, sstate::DRPState, τ::Int)
    return replenishment_problem(
        Θ;
        state=sstate,
        model_builder=m.model_builder,
        parametrization=stage_parametrization(m, τ),
    )
end

"""
$TYPEDSIGNATURES

`g_τ(y)` of stage `τ` in its context `sstate`: `⟨Θ_τ, g_τ(y)⟩` is the objective of the
stage, and the Fenchel-Young loss of the stage compares moments of `g_τ`.
"""
function stage_g(m::MultistageMaximizer, y, sstate::DRPState, τ::Int)
    return g(y; state=sstate, parametrization=stage_parametrization(m, τ))
end

function (m::MultistageMaximizer)(Θs::AbstractVector; state::DRPState, kwargs...)
    states = stage_states(state)
    length(Θs) == length(states) || throw(
        DimensionMismatch(
            "one score vector per stage: $(length(states)) stages from epoch " *
            "$(current_epoch(state)), got $(length(Θs))",
        ),
    )
    return [stage_decision(m, Θs[k], states[k], k - 1) for k in eachindex(states)]
end

"""
$TYPEDSIGNATURES

The single-stage maximizer of stage 0, the one played at inference: identical to
`generate_maximizer(b; model_builder, parametrization)`.
"""
function first_stage_maximizer(m::MultistageMaximizer)
    return LinearMaximizer(
        MaximizerProblem(m.model_builder, m.parametrization);
        g=GFeatureMap(m.parametrization),
    )
end

"""
$TYPEDSIGNATURES

Environment sitting at `state` and running on `scenario`, to solve the lookahead problem
from `state`. Same construction as `Utils.build_environment(b, sample, scenario)`: the state
is shared, not copied, and the solvers reading it do not mutate it.
"""
function environment_at(state::DRPState, scenario::Scenario)
    return Environment(;
        config=state.config, state=state, scenario=scenario, stock_ini=stock_ini(state)
    )
end

include("anticipative_solver.jl")
include("noise_features.jl")
include("transformer.jl")
