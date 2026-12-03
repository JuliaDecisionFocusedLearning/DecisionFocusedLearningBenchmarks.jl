using Test
using DecisionFocusedLearningBenchmarks
using Random
using StableRNGs: StableRNG

@testset "DecisionFocusedLearningBenchmarks tests" begin
    @testset "Code quality" begin
        include("code.jl")
    end

    include("utils.jl")
    include("interface.jl")
    include("environment.jl")

    include("argmax.jl")
    include("argmax_2d.jl")
    include("ranking.jl")
    include("subset_selection.jl")
    include("fixed_size_shortest_path.jl")
    include("maintenance.jl")
    include("warcraft.jl")
    include("vsp.jl")
    include("contextual_stochastic_argmax.jl")
    include("portfolio_optimization.jl")

    @testset "Dynamic Vehicle Scheduling Problem" begin
        include("dynamic_vsp.jl")
        include("dynamic_vsp_plots.jl")
    end
    include("dynamic_assortment.jl")
    include("replenishment.jl")
    include("replenishment_multistage.jl")
end
