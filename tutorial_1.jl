

# Creates a logistic growth model using ModelingToolkit.
begin
    using ModelingToolkit # For implementing symbolic models.
    using ModelingToolkit: t_nounits as t, D_nounits as D # Fetches time variable and differential operator.
end
begin
    # Declares symbolic variables, parameters and equations. u, r, and K becomes Julia variables
    # in the current scope (and are overwritten if one e.g. does `r = 2.0`).
    @variables u(t)
    @parameters r K
    eqs = [D(u) ~ r * u * (1 - u / K)]
    @mtkbuild log_growth = ODESystem(eqs, t)
end

# Simulates the model. Plots simulation.
begin
    using OrdinaryDiffEq # For ODE simulations.
    using Plots # For plotting.
    u0 = [u => 0.01]
    tend = 5.0
    ps_true = [r => 2.0, K => 0.5]
    oprob_true = ODEProblem(log_growth, u0, tend, ps_true)
    sol_true = solve(oprob_true)
    plot(sol_true)
end

# Generates some (normally distributed) random measurements. Plots them.
# We make the standard distribution of the noise proportional to the value of u.
begin
    using Distributions # For probability distributions (e.g. Normal which we use here).
    data_t = range(0.0, tend; length = 15)
    data_u_nonoise = sol_true(data_t; idxs = u)
    σ = 0.1
    data_u_noise = [rand(Normal(u_val, σ*u_val)) for u_val in data_u_nonoise]
    plot(sol_true; label = "u (true)", color = 1)
    plot!(data_t, data_u_noise, seriestype = :scatter, label = "u (data)", color = 1)
end

# Before we deal with the neural networks we will fetch some helper functions (which means we
# don't have to deal with some of the more obscure parts of the interfaces).
include("functions.jl")

# Creates a neural network architecture .
# The first value of the first layer (1) is the number of inputs to the network. If a fitted function
# is a function of multiple variables, this can have a number larger than 1.
# The last value of the last layer is the number of outputs. For some cases you could
# work with non-1 inputs. In practise, I haven't really done this.
# A list of activation functions are here: https://lux.csail.mit.edu/stable/api/NN_Primitives/ActivationFunctions
# Generally, softplus in the last output guarantees NN(X; θ) > 0. Alternatively, sigmoid_fast
# guarantees 0 < NN(X; θ) < 1. Here, no activation function means -∞ < NN(X; θ) < ∞.
# Sometimes, whenever `use_bias` is `true` or `false` matters for whenever fitting works.
begin
    using Lux # For neural networks.
    nn_arch = Lux.Chain(
        Lux.Dense(1 => 4, Lux.softplus, use_bias = true),
        Lux.Dense(4 => 4, Lux.softplus, use_bias = true),
        Lux.Dense(4 => 1, use_bias = true)
    )
end

# Creates an UDE model by inserting the neural network into an ODE model.
begin
    using ModelingToolkitNeuralNets # For combined ODE/NN models.
    nn = make_nn(nn_arch)
    eqs_nn = [D(u) ~ nn(u)]
    @mtkbuild log_growth_ude = ODESystem(eqs_nn, t)
end

# Next, we defines a loss function which compares the UDE's simulation to the data.
# For simplicity, we just use mean squared error. Generally, we use `set_ps` functions + `remake`
# to update the values of `ODEProblem`s with new (normal or nn) parameter values.
function loss(ps, (oprob_base, set_ps, data_t, data_u_noise))
    p = set_ps(oprob_base, ps)
    new_oprob = remake(oprob_base; p)
    new_osol = solve(new_oprob; saveat = data_t, verbose = false, maxiters = 10000)
    SciMLBase.successful_retcode(new_osol) || return Inf # Simulation failed -> Inf loss.
    return sum((u_true - u_data)^2
        for (u_true, u_data) in zip(new_osol[:u], data_u_noise))
end

# The loss function depends on a couple of "optimisation parameters" (which do not change
# during the optimisation process). Here we define these.
begin
    oprob_base = ODEProblem(log_growth_ude, u0, tend, [])
    set_ps = make_psetter(oprob_base, log_growth_ude)
    loss_params = (oprob_base, set_ps, data_t, data_u_noise)
end

# Next we create and solve and optimisation problem fitting the model's parameter to the data.
# We use the ADAM optimiser. The maxiter is how long we run ADAM, the longer the better.
# It requires an extra step, but sometimes adding an LBFGS step after Adam helps us pinpoint
# local minimums better. For this, I have generally used the versions in Optim.jl via Optimization's
# interface (https://docs.sciml.ai/Optimization/stable/optimization_packages/optim/).
begin
    using Optimization # For optimization.
    import OptimizationOptimisers: Adam # The specific optimisation method we want to use.
    p_init = random_nn_params(nn_arch)
    of = OptimizationFunction{true}(loss, AutoForwardDiff()) # Ensures we have gradients.
    opt_prob = OptimizationProblem(of, p_init, loss_params)
    @time opt_sol = solve(opt_prob, Adam(0.01); maxiters = 10000)
end

# We can now use `set_ps` to update our ode with the fitted parameters (and simulate the result).
# Sometimes the fit is not ideal, but really depends on how long we ran Adam for.
begin
    oprob_fitted = remake(oprob_base; p = set_ps(oprob_base, opt_sol.u))
    sol_fitted = solve(oprob_fitted)
    plot(sol_true; label = "u (true)", color = 1, lw = 8, la = 0.6)
    plot!(data_t, data_u_noise, seriestype = :scatter, label = "u (data)", color = 1, ms = 5)
    plot!(sol_fitted; label = "Fitted u", lw = 5, linestyle = :dash, color = :blue, la = 0.8)
end

# Finally we can extract the fitted neural network function and plot it.
# `get_fitted_nn_func` generates a weird warning. Ignore it.
begin
    # Remember to use the correct nn architecture and model input here.
    log_growth_fitted = get_fitted_nn_func(opt_sol, nn_arch, log_growth_ude)
    log_growth_true(u) = oprob_true.ps[r] * u * (1 - u / oprob_true.ps[K])
    plot(log_growth_true, 0.0, 0.6; label = "true log growth", lw = 7)
    plot!(log_growth_fitted, 0.0, 0.6; label = "NN-fitted log growth", lw = 5, linestyle = :dash)
end
