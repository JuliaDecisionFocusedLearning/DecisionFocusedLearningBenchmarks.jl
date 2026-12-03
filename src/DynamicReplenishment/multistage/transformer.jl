# Causal transformer of multistage coordination (paper, eq. 9 and Table 1):
#
#     Θ_τ = φ_w(s, ξ_{1:τ}),   τ = 0..H−1
#
# One sequence PER ITEM, along time, the items being the batch dimension:
#
#   token 0     e_{i,0} = emb_s(item features of i in state s)       (the `x` of the policy)
#   token τ ≥ 1 e_{i,τ} = emb_ξ(noise features of i in ξ_τ) + p_τ    (`multistage_noise`)
#
# masked self-attention (token τ attends to 0..τ only), then heads shared by every item and
# every stage. Like the `Dense` of `StatisticalModel`, applied item by item, the model does
# not depend on the number of items, nor on their order: it transfers across instances. The
# items do not attend to each other; what couples them is the CO layer (the quotas), as in
# the single-stage model. The noise tokens carry the counts shared by every item (number of
# customers, "no purchase").
#
# Heads:
#   θ_τ (N)        θ_skip(item features of i in s) + Dense(d => 1)(hidden state of (i, τ)):
#                  a linear part on the state, the one of `StatisticalModel`, plus the
#                  correction of the transformer, every stage
#   η_0            the η model of `StatisticalModel` on the stock-level features of `x`,
#                  read by `eta_block` — stage 0 is the current single-stage layer
#   η_τ, τ ≥ 1     softplus(Dense(d + 2 => 1)) on [hidden state of (i, τ); level features
#                  of the order level k], one per (i, k) for `full`, k = 1 only for `slope`,
#                  none for `none` (η on the order quantity, see `multistage.jl`)
#
# Stage 0 only depends on `x` (causal mask): `model(x)` returns Θ_0 alone and is the policy
# played at inference, with the maximizer of `generate_maximizer` — the same contract as
# `StatisticalModel`, so the model plugs into every rollout and evaluation of the
# single-stage code (`DFLPolicy`, `val_test`...).
#
# Warm start (`init_model`): θ_skip and η_0 are copied from a trained `StatisticalModel` (the
# SIL of a run) and the θ head of the transformer starts at zero, so that Θ_0 IS the score of
# that model at the start — multistage mirror descent then starts from the same policy as
# the two-stage one. The stages τ ≥ 1 start from the same θ (the item value in state s) and
# a fresh η head.

"""
$TYPEDEF

Transformer block with a causal mask along the sequence (dimension 2): self-attention, then
a position-wise feed-forward network, each with a residual connection followed by a layer
normalization (post-LN), as in Table 1 of the draft.

# Fields
$TYPEDFIELDS
"""
struct CausalBlock{A,L1,F,L2}
    "multi-head self-attention"
    attention::A
    "layer normalization after the attention"
    norm1::L1
    "position-wise feed-forward network, `d → 4d → d`"
    feedforward::F
    "layer normalization after the feed-forward network"
    norm2::L2
end

@layer CausalBlock

function CausalBlock(d::Int; nheads::Int=4)
    return CausalBlock(
        MultiHeadAttention(d; nheads),
        LayerNorm(d),
        Chain(Dense(d => 4d, gelu_tanh), Dense(4d => d)),
        LayerNorm(d),
    )
end

# x : d × L × B. Position τ attends to positions 1..τ only.
function (b::CausalBlock)(x::AbstractArray{<:Real,3})
    mask = make_causal_mask(x; dims=2)
    a, _ = b.attention(x; mask)
    x = b.norm1(x .+ a)
    return b.norm2(x .+ b.feedforward(x))
end

"""
$TYPEDEF

Causal transformer `Θ_τ = φ_w(s, ξ_{1:τ})` of multistage coordination, see the header of
`transformer.jl`.

- `model(x, inputs::MultistageInputs)` returns `[Θ_0, Θ_1, ..., Θ_{H−1}]`, one vector per
  stage, in the layout of the [`MultistageMaximizer`](@ref) (`Θ_τ = [θ_τ (N); η_τ]`).
- `model(x)` returns `Θ_0` alone, the score of the policy played at inference.

`x` is the feature matrix of the state (`compute_features`, item identifier on the last row),
UNSCALED: the model divides it by its own `x_scale`, and the noise tokens by `noise_scale`
(both fixed, not trained). Build it with [`generate_multistage_statistical_model`](@ref).

# Fields
$TYPEDFIELDS
"""
struct MultistageTransformer{S,E1,E2,P,B,Hs,Hθ,H0,Hη,P0<:EtaParametrization,P1<:EtaParametrization}
    "scale of the rows of `x` (the item identifier row must be 1)"
    x_scale::S
    "scale of the noise features"
    noise_scale::S
    "scale of the order levels `k` read by the η head of the stages τ ≥ 1"
    level_scale::Float32
    "embedding of the item features of the state, `item_features_size => d`"
    state_embedding::E1
    "embedding of the noise features, `NB_NOISE_FEATURES => d`"
    noise_embedding::E2
    "learned positional encodings `p_τ` of the noise tokens, `d × (T − 1)`"
    positions::P
    "causal transformer blocks"
    blocks::B
    "linear part of θ on the item features of the state, shared by every stage (the θ model of
    `StatisticalModel`)"
    θ_skip::Hs
    "head of θ on the hidden states, shared by every item and stage, `d => 1`"
    θ_head::Hθ
    "η model of stage 0, on the stock-level features of `x` (as `StatisticalModel`)"
    η_model::H0
    "η head of the stages τ ≥ 1, on [hidden state; level features]"
    η_head::Hη
    "parametrization of the η block at stage 0 (post-decision stock)"
    parametrization::P0
    "parametrization of the η block at the stages τ ≥ 1 (order quantity)"
    future_parametrization::P1
end

@layer MultistageTransformer trainable = (
    state_embedding, noise_embedding, positions, blocks, θ_skip, θ_head, η_model, η_head
)

"""
$TYPEDSIGNATURES

Causal transformer of multistage coordination on the active feature set (sizes depend on it,
as for `generate_statistical_model`: select it first).

- `d`, `nblocks`, `nheads`: width, number of blocks and of attention heads (`d` divisible by
  `nheads`), Table 1 of the draft by default.
- `x_scale` (length `stock_features_size(b) + 1`, last entry 1) and `noise_scale` (length
  `NB_NOISE_FEATURES`): fixed scales of the inputs, ones by default.
- `parametrization` (stage 0) and `future_parametrization` (stages τ ≥ 1) MUST be those of
  the [`MultistageMaximizer`](@ref) and of the parametric solver.
- `init_model`: a trained [`StatisticalModel`](@ref) (the one INSIDE a feature scaling, whose
  scale goes to `x_scale`) of the same parametrization. Its θ and η models are copied and the
  θ head of the transformer is zeroed: `model(x)` then equals `init_model(x ./ x_scale)`.
"""
function generate_multistage_statistical_model(
    b::DynamicReplenishmentBenchmark;
    seed=nothing,
    d::Int=32,
    nblocks::Int=2,
    nheads::Int=4,
    parametrization::EtaParametrization=PiecewiseConstantEta(),
    future_parametrization::EtaParametrization=parametrization,
    x_scale=nothing,
    noise_scale=nothing,
    init_model::Union{Nothing,StatisticalModel}=nothing,
)
    d % nheads == 0 || throw(ArgumentError("d = $d must be divisible by nheads = $nheads"))
    isnothing(seed) || seed!(seed)
    nx = stock_features_size(b) + 1
    xs = isnothing(x_scale) ? ones(Float32, nx) : Float32.(collect(x_scale))
    length(xs) == nx || throw(
        DimensionMismatch("x_scale of length $(length(xs)), the features have $nx rows")
    )
    ns = isnothing(noise_scale) ? ones(Float32, NB_NOISE_FEATURES) : Float32.(collect(noise_scale))
    length(ns) == NB_NOISE_FEATURES || throw(
        DimensionMismatch("noise_scale of length $(length(ns)) instead of $NB_NOISE_FEATURES")
    )
    θ_skip, θ_head, η_model = if isnothing(init_model)
        Chain(Dense(item_features_size(b) => 1)), Dense(d => 1),
        Chain(Dense(stock_features_size(b) => 1), softplus)
    else
        init_model.parametrization == parametrization || throw(
            ArgumentError(
                "init_model has parametrization $(init_model.parametrization), the " *
                "transformer $(parametrization) at stage 0",
            ),
        )
        head = Dense(d => 1)
        head.weight .= 0
        head.bias .= 0
        deepcopy(init_model.θ_model), head, deepcopy(init_model.η_model)
    end
    return MultistageTransformer(
        xs,
        ns,
        Float32(ub_same_item(b)),
        Dense(item_features_size(b) => d),
        Dense(NB_NOISE_FEATURES => d),
        0.02f0 .* randn(Float32, d, max(max_steps(b) - 1, 1)),
        Tuple(CausalBlock(d; nheads) for _ in 1:nblocks),
        θ_skip,
        θ_head,
        η_model,
        Chain(Dense(d + 2 => 1), softplus),
        parametrization,
        future_parametrization,
    )
end

# Column of level j = 1 of each item in the stock-level feature matrix (item identifier on
# the last row of `x`), as in `StatisticalModel`.
function _item_starts(x::AbstractMatrix)
    item_ids = @view x[end, :]
    return [findfirst(==(i), item_ids) for i in 1:maximum(Int, item_ids)]
end

# η block of the stage τ ≥ 1 from the hidden states `h` (d × N) of the stage. Level features
# of (i, k): [k; ub_i − k] / level_scale, precomputed in `inputs` (`_order_levels`).
_next_eta(::NoEta, head, h, inputs, τ, level_scale) = similar(h, 0)

# a single slope per item, read at level k = 1
function _next_eta(::SlopeEta, head, h, inputs, τ, level_scale)
    ub = inputs.next_ub[τ]
    levels = vcat(ones(Float32, 1, length(ub)), Float32.(ub' .- 1)) ./ level_scale
    return vec(head(vcat(h, levels)))
end

function _next_eta(::PiecewiseConstantEta, head, h, inputs, τ, level_scale)
    items = inputs.next_level_items[τ]
    isempty(items) && return similar(h, 0)
    return vec(head(vcat(h[:, items], inputs.next_levels[τ] ./ level_scale)))
end

function (m::MultistageTransformer)(x::AbstractMatrix, inputs::MultistageInputs)
    xs = x ./ m.x_scale
    starts = _item_starts(xs)
    N = length(starts)
    d = size(m.positions, 1)
    L = size(inputs.noise, 3)
    L == length(inputs.next_ub) ||
        throw(DimensionMismatch("$L noise tokens but $(length(inputs.next_ub)) stage contexts"))
    size(inputs.noise, 2) == N ||
        throw(DimensionMismatch("noise tokens for $(size(inputs.noise, 2)) items, x has $N"))
    L <= size(m.positions, 2) || throw(
        DimensionMismatch("$L noise tokens, the model has $(size(m.positions, 2)) positions")
    )

    # token 0: the item features of the state
    nb_item_features = size(m.state_embedding.weight, 2)
    x_item = xs[1:nb_item_features, starts]                                # F × N
    e0 = reshape(m.state_embedding(x_item), d, 1, N)
    seq = if L == 0
        e0
    else
        ξ = inputs.noise ./ m.noise_scale                                  # F × N × L
        eξ = reshape(m.noise_embedding(reshape(ξ, size(ξ, 1), :)), d, N, L)
        eξ = permutedims(eξ, (1, 3, 2)) .+ m.positions[:, 1:L]             # d × L × N
        cat(e0, eξ; dims=2)                                                # d × H × N
    end
    h = seq
    for block in m.blocks
        h = block(h)
    end
    H = L + 1
    # θ[τ + 1, i] = linear part on the state + correction on the hidden state of (i, τ)
    θ = reshape(m.θ_head(reshape(h, d, :)), H, N) .+ reshape(m.θ_skip(x_item), 1, N)

    Θ0 = vcat(θ[1, :], eta_block(m.parametrization, m.η_model, xs[1:(end - 1), :], starts))
    L == 0 && return [Θ0]
    Θnext = [
        vcat(
            θ[τ + 1, :],
            _next_eta(
                m.future_parametrization, m.η_head, h[:, τ + 1, :], inputs, τ, m.level_scale
            ),
        ) for τ in 1:L
    ]
    return vcat([Θ0], Θnext)
end

# Score of the policy at inference (paper, Sec. 5.3): Θ_0 = φ_w(s), no noise.
function (m::MultistageTransformer)(x::AbstractMatrix)
    return only(m(x, first_stage_inputs(maximum(Int, @view x[end, :]))))
end
