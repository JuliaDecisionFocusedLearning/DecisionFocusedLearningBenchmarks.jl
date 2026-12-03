module DecisionFocusedLearningBenchmarks

using DataDeps
using Requires: @require

function __init__()
    function _euro_neurips_unpack(local_filepath)
        directory = dirname(local_filepath)
        unpack(local_filepath)
        # Move instances and delete the rest
        for filepath in readdir(
            joinpath(directory, "euro-neurips-vrp-2022-quickstart-main", "instances");
            join=true,
        )
            if endswith(filepath, ".txt")
                mv(filepath, joinpath(directory, basename(filepath)))
            end
        end
        rm(joinpath(directory, "euro-neurips-vrp-2022-quickstart-main"); recursive=true)
        return nothing
    end
    # Register the Warcraft dataset
    ENV["DATADEPS_ALWAYS_ACCEPT"] = "true"
    register(
        DataDep(
            "warcraft",
            """
            Warcraft shortest path dataset (only the 12x12 grids are kept after unpacking).
            Source: Vlastelica et al., "Differentiation of Blackbox Combinatorial Solvers", ICLR 2020.
            DOI: 10.17617/3.YJCQ5S (Edmond, Max Planck), license CC BY 4.0.
            The download is about 915 MB.
            """,
            "https://edmond.mpg.de/api/access/datafile/102059",
            "5a1e534a02bc2271bcfa16f0b1e504417b166f78aa4a02148def98b2381decf4";
            post_fetch_method=Warcraft.unpack_warcraft_12x12,
        ),
    )

    register(
        DataDep(
            "dvrptw",
            "EURO-NeurIPS challenge 2022 dataset for the dynamic vehicle routing problem with time windows",
            "https://github.com/ortec/euro-neurips-vrp-2022-quickstart/archive/refs/heads/main.zip";
            post_fetch_method=_euro_neurips_unpack,
        ),
    )

    # Gurobi setup
    @info "If you have Gurobi installed and want to use it, make sure to `using Gurobi` in order to enable it."
    @require Gurobi = "2e9cd046-0924-5485-92f1-d5272153d98b" include("gurobi_setup.jl")
    return nothing
end

include("Utils/Utils.jl")

include("Argmax/Argmax.jl")
include("Argmax2D/Argmax2D.jl")
include("Ranking/Ranking.jl")
include("SubsetSelection/SubsetSelection.jl")
include("Warcraft/Warcraft.jl")
include("FixedSizeShortestPath/FixedSizeShortestPath.jl")
include("PortfolioOptimization/PortfolioOptimization.jl")
include("StochasticVehicleScheduling/StochasticVehicleScheduling.jl")
include("ContextualStochasticArgmax/ContextualStochasticArgmax.jl")
include("DynamicVehicleScheduling/DynamicVehicleScheduling.jl")
include("DynamicAssortment/DynamicAssortment.jl")
include("Maintenance/Maintenance.jl")

using .Utils

# Interface
export AbstractBenchmark,
    AbstractStaticBenchmark,
    AbstractStochasticBenchmark,
    AbstractDynamicBenchmark,
    DataSample
export ExogenousStochasticBenchmark,
    EndogenousStochasticBenchmark, ExogenousDynamicBenchmark, EndogenousDynamicBenchmark
export AbstractEnvironment, SeededEnvironment
export get_seed, is_terminated, observe, reset!, reset_to_initial!, step!

export Policy, evaluate_policy!, rollout_step!
export AbstractPolicy,
    DynamicPolicy,
    StaticPolicy,
    StochasticPolicy,
    AbstractStepPolicy,
    AbstractTrajectoryPolicy

export generate_instance,
    generate_sample,
    generate_dataset,
    build_environment,
    generate_environment,
    generate_environments
export generate_scenario, generate_context
export generate_baseline_policies
export SampleAverageApproximation
export generate_statistical_model
export generate_maximizer
export generate_anticipative_solver, generate_parametric_anticipative_solver
export is_exogenous, is_endogenous
export is_minimization_problem

export objective_value
export has_visualization, plot_context, plot_sample, plot_trajectory, animate_trajectory
export compute_gap

export AbstractMetric, AbstractStaticMetric, AbstractDynamicMetric
export Metric, StaticMetric, DynamicMetric
export ObjectiveMetric, RewardMetric, RelativeGapMetric, DynamicGapMetric
export MetricStats,
    evaluate_metric, metric_name, metric_description, metric_benchmark, plot_metric

# Export all benchmarks
using .Argmax
using .Argmax2D
using .Ranking
using .SubsetSelection
using .Warcraft
using .FixedSizeShortestPath
using .PortfolioOptimization
using .StochasticVehicleScheduling
using .ContextualStochasticArgmax
using .DynamicVehicleScheduling
using .DynamicAssortment
using .Maintenance

export Argmax2DBenchmark
export ArgmaxBenchmark
export DynamicAssortmentBenchmark
export DynamicVehicleSchedulingBenchmark
export FixedSizeShortestPathBenchmark
export PortfolioOptimizationBenchmark
export RankingBenchmark
export StochasticVehicleSchedulingBenchmark
export SubsetSelectionBenchmark
export WarcraftBenchmark
export MaintenanceBenchmark
export ContextualStochasticArgmaxBenchmark

end # module DecisionFocusedLearningBenchmarks
