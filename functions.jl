# Packages required for some internal stuff.
using ComponentArrays
using StableRNGs

# Because we can call ModelingTToolkit functions quite a few times.
MTK = ModelingToolkit

# Sets a Stable RNG. This will affect all randomness. In principle, if this is not updated,
# all workflows should be reproducible across Julia sessions.
stable_rng = StableRNG(1234)

# Creates a symbolic neural network function from a neural network architecture.
# Basically hides some of the annoying extra steps MTKNeuralNets requires.
# NOTE: If one have several neural networks in one, need to modify them here to give them different names.
function make_nn(nn_arch)
    # I don't guarantee code works if these are not 1.
    n_input = nn_arch.layers[1].in_dims
    n_output = nn_arch.layers[end].out_dims
    @assert n_input == 1 "Input dimension must be 1"
    @assert n_output == 1 "Output dimension must be 1"

    # Essentially a neural network creates two parameters in a model. One with the network
    # architecture and one with the weights. Later we need to distinguish them, so here we
    # use a trick with different names to tell them apart.
    nn_name = :nn_name # For the neural network itself.
    nn_p_name = :θ_NN # For the parameter which are the neural network's parametrisation.
    sym_nn, θ = SymbolicNeuralNetwork(; chain = nn_arch, n_input, n_output,
        nn_name, nn_p_name, rng = stable_rng)
    return x -> sym_nn([x], θ)[1]
end

# Generates random neural network parameter values from which to start the fitting.
# Lux generally use component arrays, MTK normal vectors, to store parameter values. Moving
# everything to vectors only is one reason things are slightly annoying.
function random_nn_params(nn_arch; rng = stable_rng)
    return Vector(ComponentArray(Lux.initialparameters(rng, nn_arch)))
end

# Creates a special function we can use to update the parameters in a ODEProblem.
# This should be performant and work well with automatic differentiation.
function make_psetter(odeprob, model)
    relevant_ps = make_optim_param_array(model)
    return ModelingToolkit.setp_oop(odeprob, relevant_ps)
end

# From a model, extract a vector with all the parameters we wishes to fit.
# Things are stored a bit weird, so this is a bit non-intuitive.
# The neural network values are stored as a single "vector parameters", to make things work
# I here have to expand it to one parameter for each of its vector values.
function make_optim_param_array(model)
    # Separates the three types of parameters.
    ps_normal = filter(is_normal_p, parameters(model))
    ps_nn = filter(is_nn_p, parameters(model))
    ps_nn_vals = filter(is_nn_val_p, parameters(model))

    # Expands the neural network parameters (they are vector parameters) and create one array.
    ps_nn_vals_expanded = vcat([MTK.wrap(p) for p in ps_nn_vals]...)
    return [ps_normal; ps_nn_vals_expanded]
end

# For a parameter in a MTK/Catalyst-type model, check what type of parameter it is.
# Here I simply use the fact that I have hard-coded stuff to determine which one.
is_normal_p(p) = (MTK.getname(p) ∉ [:nn_name, :θ_NN])
is_nn_p(p) = (MTK.getname(p) == :nn_name)
is_nn_val_p(p) = (MTK.getname(p) == :θ_NN)

# For a model with more neural network and parameters, generate a random initial parameter
# set to start the optimisation from. Basically, we create a vector with all normal parameter
# values first, and then expand each set of neutral network parameter values and have them
# after that. It is a bit hack-y.
function random_p_init(model, ps_ranges, nn_arch)
    # Prepare creation of the initial parameter values.
    optim_ps = make_optim_param_array(model)
    p_init_vals = fill(-100000.0, length(make_optim_param_array(model)))
    nn_p_idx = 1
    nn_init_vals = random_nn_params(nn_arch)

    # Loops through all values and assign a correct value in the vector.
    for (idx, p_sym) in enumerate(optim_ps)
        if is_normal_p(p_sym)
            minmax = ps_ranges[MTK.getname(p_sym)]
            p_init_vals[idx] = rand(Uniform(minmax...))
        elseif is_nn_val_p(p_sym)
            p_init_vals[idx] = nn_init_vals[nn_p_idx]
            nn_p_idx += 1
        else
            error("Unknown parameter type: $(MTK.getname(p_sym))")
        end
    end

    return nn_init_vals
end

# Creates a normal function of a fitted neural network function.
# This is a stupid way to do it, which is a result of two different non-user friendly
# interfaces. I barely understand what is going on.
function get_fitted_nn_func(opt_sol, nn_arch, model)
    # Creates a dummy ODEProblem consisting of only the neural network. Ensures it has the same
    # parameter structure as our UDE.
    nn_func = make_nn(nn_arch)
    @variables input($(MTK.t_nounits))
    eqs_dummy = [MTK.D_nounits(input) ~ nn_func(input)]
    @mtkbuild osys_dummy = ODESystem(eqs_dummy, MTK.t_nounits, [input], parameters(model))
    ps_dummy = Pair.(make_optim_param_array(model), fill(0.0, length(make_optim_param_array(model))))
    oprob_dummy = ODEProblem(osys_dummy, [input => 0.00], 1.0, ps_dummy)
    oprob_dummy = remake(oprob_dummy; p = set_ps(oprob_dummy, opt_sol.u))

    # Creates a function evaluating the ODE in the correct manner to get the value.
    return function(x)
        oprob_remake = remake(oprob_dummy; u0 = [input => x])
        return oprob_remake.f(oprob_remake.u0, oprob_remake.p, 0.0)[1]
    end
end
