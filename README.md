# UDEs-in-Julia-Tutorial

A simple tutorial of how to insert neural networks into ODEs using ModelingToolkitNeuralNets. Either into ODEs created using ModelingToolkit or CRNs created using Catalyst.

### Repository structure

There are three tutorials that cover:
1) Fitting a basic single-variable UDE (logistic equation) where the full rhs is a neural network.
2) Fitting a 2 variable UDE (a CRN) where the right hand side mixes equations and neural networks. It also contain non-neural network parameters.
3) Identical to (2), but performs the fit in an multistart ensemble.

Each tutorial can be run independently from the others. The repository also contains a "functions.jl" file where I hide some of the more annoying and incomprehensible bits of the ModelingToolkitNeuralNets interface...

### Directory initiation
To initiate the directory, run
```julia
using Pkg
Pkg.activate(".")
Pkg.instantiate()
```