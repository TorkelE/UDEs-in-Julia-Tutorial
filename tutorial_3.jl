# Here we continue from the previous tutorial, but performs a multistart ensemble fit.

# The first steps are identical to previously.
using Catalyst, Distributions, OrdinaryDiffEq, Plots
begin
    xy_loop = @reaction_network begin
        hill(Y,v,K,n), 0 --> X
        X, 0 --> Y
        d, (X,Y) --> 0
    end
    u0 = [:X => 2.0, :Y => 0.1]
    tend = 45.0
    ps_true = [:v => 1.1, :K => 2.0, :n => 3.0, :d => 0.5]
    oprob_true = ODEProblem(xy_loop, u0, tend, ps_true)
    sol_true = solve(oprob_true)
    plot(sol_true)
end
begin
    data_t = range(0.0, tend; length = 20)
    measured_sps = [:X, :Y]
    σ = 0.1
    measurements = Dict(
        sp => [rand(Normal(val, val * σ))
        for val in sol_true(data_t; idxs = sp)]
        for sp in measured_sps
    )
    plot(sol_true; label = ["X (true)" "Y (true)"])
    plot!(data_t, measurements[:X], seriestype = :scatter, label = ["X (data)"], color = 1)
    plot!(data_t, measurements[:Y], seriestype = :scatter, label = ["Y (data)"], color = 2)
end
begin
    using Lux, ModelingToolkitNeuralNets
    include("functions.jl")
end
begin
    nn_arch = Lux.Chain(
        Lux.Dense(1 => 3, Lux.softplus, use_bias = false),
        Lux.Dense(3 => 3, Lux.softplus, use_bias = false),
        Lux.Dense(3 => 1, Lux.softplus, use_bias = false)
    )
    nn_func = make_nn(nn_arch)
    xy_loop_ude = @reaction_network begin
        $nn_func(Y), 0 --> X
        X, 0 --> Y
        10^d, (X,Y) --> 0 # `10^d` means we can fit d at the log scale.
    end
end
function loss(ps, (oprob_base, set_ps, data_t, measurements))
    p = set_ps(oprob_base, ps)
    new_oprob = remake(oprob_base; p)
    new_osol = solve(new_oprob; saveat = data_t, verbose = false, maxiters = 10000)
    SciMLBase.successful_retcode(new_osol) || return Inf
    measured_sps = keys(measurements)
    return sum(sum(
        (val_true - val_data)^2
        for (val_true, val_data) in zip(new_osol[sps], measurements[sps]))
        for sps in measured_sps)
end
begin
    oprob_base = ODEProblem(xy_loop_ude, u0, tend, [:d => 0.0]) # The d value can be anything, it is never used directly.
    set_ps = make_psetter(oprob_base, xy_loop_ude)
    loss_params = (oprob_base, set_ps, data_t, measurements)
end
begin
    ps_ranges = Dict(
        :d => (-2.0, 2.0)
    )
    p_init = random_p_init(xy_loop_ude, ps_ranges, nn_arch)
end

# Next we create an OptimizationProblem, again like previously.
begin
    using Optimization
    import OptimizationOptimisers: Adam
    of = OptimizationFunction{true}(loss, AutoForwardDiff())
    opt_prob = OptimizationProblem(of, p_init, loss_params)
end

# Next we create a problem function. It describes how to modify the original problem at the start
# of each run in the ensemble. Here, we just replace the initial parameter guess with a new randomised one.
# See docs here: diffeq.sciml.ai/dev/features/ensemble/
function prob_func(prob, i, repeat)
    return remake(prob; u0 = random_p_init(xy_loop_ude, ps_ranges, nn_arch))
end

# Next we create an ensemble problem which we can solve n times using the `trajectories` argument.
# `EnsembleThreads` is how we want to parallelise things (use `EnsembleDistributed` for multi-core).
begin
    of = OptimizationFunction{true}(loss, AutoForwardDiff())
    opt_prob = OptimizationProblem(of, p_init, loss_params)
    ens_opt_prob = EnsembleProblem(opt_prob; prob_func)
    @time ens_opt_sol = solve(ens_opt_prob, Adam(0.01), EnsembleThreads(); maxiters = 100000, trajectories = 5)
end

# The ensemble solution stores the result in its `u` field.
ens_opt_sol.u[1] # Solution 1.
ens_opt_sol.u[2] # Solution 2.
ens_opt_sol.u[3] # Solution 3.
ens_opt_sol.u[4] # Solution 4.
ens_opt_sol.u[5] # Solution 5.

# We can find the best one:
best_sol = ens_opt_sol.u[argmin(opt_sol.objective for opt_sol in ens_opt_sol.u)]

# We can display info on the best fit.
begin
    oprob_fitted = remake(oprob_base; p = set_ps(oprob_base, best_sol.u))
    sol_fitted = solve(oprob_fitted)
    plot(sol_true; label = ["X (true)" "Y (true)"], color = [1 2], lw = 8, la = 0.6)
    plot!(data_t, measurements[:X], seriestype = :scatter, label = ["X (data)"], color = 1)
    plot!(data_t, measurements[:Y], seriestype = :scatter, label = ["Y (data)"], color = 2)
    plot!(sol_fitted; label = ["X (fitted)" "Y (fitted)"], color = [:blue :red], lw = 4, linestyle = :dash, la = 0.8)
end
10 ^ oprob_fitted.ps[:d]
begin
    hill_fitted = get_fitted_nn_func(best_sol, nn_arch, xy_loop_ude)
    v, K, n = oprob_true.ps[[:v, :K, :n]]
    hill_true(Y) = v * (Y^n) / (Y^n + K^n)
    plot(hill_true, 0.0, 4.5; label = "true hill", lw = 7)
    plot!(hill_fitted, 0.0, 4.5; label = "NN-fitted hill", lw = 5, linestyle = :dash)
end

# Here we plot all fitted functions with good enough a loss value.
begin
    loss_thres = best_sol.objective * 1.5
    good_opt_sols = filter(opt_sol -> opt_sol.objective < loss_thres, ens_opt_sol.u)
end
begin
    v, K, n = oprob_true.ps[[:v, :K, :n]]
    hill_true(Y) = v * (Y^n) / (Y^n + K^n)
    plot(hill_true, 0.0, 4.5; label = "true hill", lw = 7, color = :black)
    for opt_sol in good_opt_sols
        hill_fitted = get_fitted_nn_func(opt_sol, nn_arch, xy_loop_ude)
        plot!(hill_fitted, 0.0, 4.5; label = "NN-fitted hill (loss $(opt_sol.objective))", lw = 5, linestyle = :dash, la = 0.6)
    end
    plot!()
end
