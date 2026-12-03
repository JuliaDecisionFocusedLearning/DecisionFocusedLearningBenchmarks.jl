# Noise tokens of the causal model (paper, eq. 9).
#
# In the lookahead problem from `state` at epoch `t`, the decision of stage τ (epoch t + τ)
# may depend on `s` and on the noise observed since: the customers of epochs t..t+τ−1. The
# customers of epoch t + τ − 1 arrive after the order of that epoch and before the order of
# epoch t + τ, so they are the τ-th noise token, ξ_τ.
#
# What a token may hold, and what it may not:
#   - the customers of epoch t + τ − 1: their number and their preferences, observed once the
#     epoch is over (assumption of the draft: at t + 1 the scenario of t is observed);
#   - the EXOGENOUS context of epoch t + τ, known in advance: its quotas, the remaining
#     horizon;
#   - NEVER the stock, the sales or the features of the state at t + τ: they depend on the
#     earlier decisions, which are variables of the decomposition step (that state does not
#     exist yet when the stage-τ score is computed).
#
# Preferences are only read through the purchase rule of the environment (`apply_sales!`:
# a customer buys the first item he prefers to « no purchase » that is in stock), never
# through the utility values: `first_i` counts the customers who would buy `i` if every item
# were in stock, `accept_i` those who would buy `i` if it were the only one in stock. These
# are outcomes of replaying the observed customers against a stock, as the `:v2` features
# do with simulated ones.

"""
Number of noise features per item and per token, see [`customer_noise_features`](@ref).
"""
const NB_NOISE_FEATURES = 8

"""
$TYPEDSIGNATURES

Features of the noise token of the customers `utilities` (one utility vector per customer,
"no purchase" last, as in `Scenario`), in the context of the next decision epoch
`next_epoch`. Matrix `NB_NOISE_FEATURES × N`, column `i`:

1. number of customers
2. customers who prefer "no purchase" to every item
3. `first_i`: customers whose preferred item is `i` (they buy `i` if everything is in stock)
4. `first_i · p_i`
5. `accept_i`: customers who prefer `i` to "no purchase" (they buy `i` if it is the only
   item in stock)
6. `accept_i · p_i`
7. `max_quotas[next_epoch, i]`: largest order of `i` at the next epoch (exogenous)
8. remaining horizon after the next epoch, `T − next_epoch` (exogenous)
"""
function customer_noise_features(
    config::DynamicReplenishmentBenchmark,
    utilities::AbstractVector{<:AbstractVector{<:Real}},
    next_epoch::Int,
)
    N = item_count(config)
    p = prices(config)
    first_choice = zeros(Int, N)
    accept = zeros(Int, N)
    no_purchase = 0
    for u in utilities
        u_none = u[N + 1]
        best, i_best = u_none, 0
        for i in 1:N
            if u[i] > u_none
                accept[i] += 1
                u[i] > best && ((best, i_best) = (u[i], i))
            end
        end
        iszero(i_best) ? (no_purchase += 1) : (first_choice[i_best] += 1)
    end
    n = length(utilities)
    mq = max_quotas(config)[next_epoch, :]
    remaining = max_steps(config) - next_epoch
    F = Matrix{Float32}(undef, NB_NOISE_FEATURES, N)
    for i in 1:N
        F[1, i] = n
        F[2, i] = no_purchase
        F[3, i] = first_choice[i]
        F[4, i] = first_choice[i] * p[i]
        F[5, i] = accept[i]
        F[6, i] = accept[i] * p[i]
        F[7, i] = mq[i]
        F[8, i] = remaining
    end
    return F
end

"""
$TYPEDSIGNATURES

Noise tokens of the lookahead problem from `state` on `scenario`: array
`NB_NOISE_FEATURES × N × (H − 1)`, slice `τ` = the customers of epoch `t + τ − 1` in the
context of epoch `t + τ` ([`customer_noise_features`](@ref)). The customers of the last epoch
`T` are never used: no decision follows them. Empty third dimension at the last epoch.
"""
function multistage_noise(state::DRPState, scenario::Scenario)
    config = state.config
    t = current_epoch(state)
    L = nb_stages(state) - 1
    out = zeros(Float32, NB_NOISE_FEATURES, item_count(config), L)
    for τ in 1:L
        out[:, :, τ] = customer_noise_features(config, scenario.utilities[t + τ - 1], t + τ)
    end
    return out
end

"""
$TYPEDEF

Inputs of the causal model beyond the state features `x`, for one lookahead problem
(`state`, `scenario`): what the stages `τ ≥ 1` see. Built by [`multistage_inputs`](@ref).

# Fields
$TYPEDFIELDS
"""
struct MultistageInputs
    "noise tokens, `NB_NOISE_FEATURES × N × (H − 1)` ([`multistage_noise`](@ref))"
    noise::Array{Float32,3}
    "`ub` of the context of each stage `τ ≥ 1` (`max_quotas[t + τ, :]`): it sets the length
    of the η block of `Θ_τ`"
    next_ub::Vector{Vector{Int}}
    "per stage `τ ≥ 1`, the item of each order level `(i, k)`, `k = 1..ub_i`, grouped by item
    (the layout of the `full` η block)"
    next_level_items::Vector{Vector{Int}}
    "per stage `τ ≥ 1`, the raw features `[k; ub_i − k]` of each order level, `2 × Σ ub`"
    next_levels::Vector{Matrix{Float32}}
end

# Order levels (i, k), k = 1..ub_i, grouped by item: their item and features [k; ub_i − k].
# Integer bookkeeping kept out of the model's forward pass (Zygote cannot trace it).
function _order_levels(ub::AbstractVector{<:Integer})
    items = Int[]
    levels = Float32[]
    for i in eachindex(ub), k in 1:ub[i]
        push!(items, i)
        append!(levels, (k, ub[i] - k))
    end
    return items, reshape(levels, 2, length(items))
end

function MultistageInputs(noise::Array{Float32,3}, next_ub::Vector{Vector{Int}})
    levels = map(_order_levels, next_ub)
    return MultistageInputs(noise, next_ub, first.(levels), last.(levels))
end

"""
$TYPEDSIGNATURES

[`MultistageInputs`](@ref) of the lookahead problem from `state` on `scenario`.
"""
function multistage_inputs(state::DRPState, scenario::Scenario)
    H = nb_stages(state)
    next_ub = [ub_per_item(stage_state(state, τ)) for τ in 1:(H - 1)]
    return MultistageInputs(multistage_noise(state, scenario), next_ub)
end

"""
$TYPEDSIGNATURES

Inputs with no stage after the first, for the inference call `model(x)`.
"""
first_stage_inputs(N::Int) = MultistageInputs(zeros(Float32, NB_NOISE_FEATURES, N, 0), Vector{Int}[])
