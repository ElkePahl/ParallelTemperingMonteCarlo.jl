# ======================================================================================== #
# This test ensures that after performing a step, distance matrices, tangent matrices, and
# energies are updated consistently, i.e. that recalculating these properties from the
# current configuration yields the same result as the updated values.
using Test
using ParallelTemperingMonteCarlo
using StaticArrays
using LinearAlgebra
using ParallelTemperingMonteCarlo.MCMoves: AtomDisplacement, AtomSwap, VolumeChange

include(joinpath(@__DIR__, "potentialfile.jl"))  # runnerpotential (two species, 4 + 2)

"""
    get_enthalpy_change(
        ΔE::Float64, ensemble::NPT, volume_changed::Float64, volume_unchanged::Float64,
    )
    get_enthalpy_change(
        ΔE::Float64,
        ensemble::NPT,
        volume_changed::Float64,
        xy_changed::Float64,
        z_changed::Float64,
        volume_unchanged::Float64,
        xy_unchanged::Float64,
        z_unchanged::Float64,
    )
Compute the change in enthalpy of a trial move. Two methods, one for NPT, one for NσT.
"""
function get_enthalpy_change(
    ΔE::Float64, ensemble::NPT, volume_changed::Float64, volume_unchanged::Float64
)
    ΔH = ΔE + ensemble.pressure * (volume_changed - volume_unchanged)
    return ΔH
end
function get_enthalpy_change(
    ΔE::Float64,
    ensemble::NPT,
    volume_changed::Float64,
    xy_changed::Float64,
    z_changed::Float64,
    volume_unchanged::Float64,
    xy_unchanged::Float64,
    z_unchanged::Float64,
)
    crude_ΔH = get_enthalpy_change(ΔE, ensemble, volume_changed, volume_unchanged)
    stress_correction =
        ensemble.reference_length * (
            ensemble.stress_tensor[1] * (xy_changed^2 - xy_unchanged^2) +
            ensemble.stress_tensor[2] * 0.5 * (z_changed^2 - z_unchanged^2)
        )
    full_ΔH = crude_ΔH + stress_correction
    return full_ΔH
end

"""
    generate_config(ensemble, boundary_condition)

Generate a (uniform) random configuration that fits into boundary condition.
"""
function generate_config(ensemble, boundary_condition)
    positions = SVector{3,Float64}[]

    while length(positions) < sum(ensemble.n_atoms)
        pos = 10 * @SVector(rand(3)) .- 5
        pos = check_boundary(boundary_condition, pos)
        if !isnothing(pos)
            push!(positions, pos)
        end
    end
    return Config(positions, boundary_condition)
end

# Potentials
pot_ne = ELJPotentialEven{6}([
    -10.5097942564988,
    989.725135614556,
    -101383.865938807,
    3918846.12841668,
    -56234083.4334278,
    288738837.441765,
])
potB_ne = ELJPotentialB{6}(
    [0.0005742, -0.4032, -0.2101, -0.0595, 0.0606, 0.1608],
    [-0.01336, -0.02005, -0.1051, -0.1268, -0.1405, -0.1751],
    [-0.1132, -1.5012, 35.6955, -268.7494, 729.7605, -583.4203],
)
pot_lut = LookupTablePotential(
    joinpath(@__DIR__, "../scripts/lookup-tables/LookupTable_Neon_B0.3_MP2.txt")
)

pot_embedded = EmbeddedAtomPotential(8.482, 4.692, 0.0013597241, 4.724325, 27.561)
pot_runner_2atom = runnerpotential

"""
    single_species_runner()

A single-species `RuNNerPotential` built from the Cu network and symmetry-function settings
in `potentialfile.jl`: 10 radial and 78 angular functions, matching the network's 88 inputs.
The energies are not physical; the tests only check that cached values stay consistent.
"""
function single_species_runner()
    radial = [
        RadialType2{Float64}(X[i, 2], X[i, 4], 1, G_value_vec[2(i - 1) + k]) for
        i in axes(X, 1) for k in 1:2
    ]
    angular = [
        AngularType3{Float64}(v[1], v[2], v[3], 11.338, 1, G_value_vec[10 + 3(j - 1) + k])
        for (j, v) in enumerate(V) for k in 1:3
    ]
    return RuNNerPotential(nnpcu, radial, angular)
end
pot_runner = single_species_runner()

# RuNNer is only trained on physical configurations (random ones hit the short-distance
# guard, which returns a placeholder energy), so use a fixed 6-atom cluster for it.
function runner_config()
    positions = [
        SVector(2.36, 2.36, 0.0),
        SVector(6.99, 2.33, 0.0),
        SVector(2.33, 6.99, 0.0),
        SVector(-2.36, 2.36, 0.0),
        SVector(-6.99, 2.33, 0.0),
        SVector(-2.33, 6.99, 0.0),
    ]
    return Config(positions, SphericalBC(; radius=8.0))
end

"""
    generate_test_cases(n_atoms)

Generate test cases: combinations of boundary conditions, ensembles, potentials and move
options. Each case is `id => (config, ensemble, potential, move_strategy, max_displ)`, where
`max_displ` overrides the atom displacement step size unless it is `nothing`.
"""
function generate_test_cases(n_atoms)
    test_cases = []
    function add_case!(config, ensemble, potential; kwargs...)
        options = isempty(kwargs) ? "" : ", " * join(("$k=$v" for (k, v) in kwargs), ", ")
        bc = config.boundary_condition
        volume_type = if !(ensemble isa NPT)
            ""
        elseif !ensemble.separated_volume
            " isotropic"
        elseif !iszero(ensemble.stress_tensor)
            " separated+stress"
        else
            " separated"
        end
        id =
            "$(nameof(typeof(ensemble)))$volume_type, $(nameof(typeof(potential))), " *
            "$(nameof(typeof(bc)))$options"
        # With scaled=true the step is max_displ times the box size; keep it small so
        # random configurations don't produce near-overlaps whose huge energies make the
        # incremental energy update lose precision.
        max_displ = get(kwargs, :scaled, false) ? 0.02 : nothing
        strategy = MoveStrategy(ensemble; kwargs...)
        push!(test_cases, id => (config, ensemble, potential, strategy, max_displ))
        return nothing
    end

    bcs = (
        SphericalBC(; radius=5.0),
        CubicBC(5.0),
        RectangularBC(5.0, 5.0),
        RhombicBC(5.0, 5.0),
    )
    stressed_npt = NPT(n_atoms, n_atoms, 1, 0, 50e9, true, [0.05, -0.1], 23.0)

    # Dimer and EAM potentials on random configurations.
    for bc in bcs, potential in (pot_ne, potB_ne, pot_lut, pot_embedded)
        add_case!(generate_config(NVT(n_atoms), bc), NVT(n_atoms), potential)

        # Volume moves only support dimer potentials.
        potential isa AbstractDimerPotential || continue
        ensembles = if bc isa CubicBC
            (NPT(n_atoms, 0.01, false),)
        elseif bc isa RectangularBC
            (NPT(n_atoms, 0.01, false), NPT(n_atoms, 0.01, true), stressed_npt)
        elseif bc isa RhombicBC
            (NPT(n_atoms, 0.01, false), NPT(n_atoms, 0.01, true))
        else
            ()
        end
        for ensemble in ensembles
            add_case!(generate_config(ensemble, bc), ensemble, potential)
        end
    end

    # Atom displacement options, on one potential and every boundary condition.
    for bc in bcs, gaussian in (false, true), scaled in (false, true)
        (gaussian || scaled) || continue  # the default is covered above
        scaled && bc isa SphericalBC && continue  # scaling needs a box
        add_case!(generate_config(NVT(n_atoms), bc), NVT(n_atoms), pot_ne; gaussian, scaled)
    end

    # RuNNer potentials, on a fixed physical cluster.
    add_case!(runner_config(), NVT(6), pot_runner)
    add_case!(runner_config(), NVT(6), pot_runner_2atom)
    add_case!(runner_config(), NNVT([4, 2]; n_atom_swaps=6), pot_runner_2atom)

    return test_cases
end

"""
    test_cached_variables(mc_state)

Check that the variables cached in `mc_state.potential_variables` match the ones obtained
by setting up a new state from scratch on the current configuration.
"""
function test_cached_variables(mc_state)
    return test_cached_variables(mc_state, mc_state.potential_variables)
end
function test_cached_variables(mc_state, vars)
    fresh = MCState(mc_state.temp, mc_state.config, mc_state.ensemble, mc_state.potential)
    fresh_vars = fresh.potential_variables
    for field in fieldnames(typeof(vars))
        startswith(string(field), "new_") && continue  # trial-move scratch space
        if getfield(vars, field) isa AbstractArray
            @test getfield(vars, field) ≈ getfield(fresh_vars, field)
        end
    end
    @test mc_state.en_tot ≈ fresh.en_tot
    return nothing
end

# These tests check that performing (or rejecting) a MC step correctly updates the energy,
# the distance matrix and (when applicable) the tangent matrix. The test is performed on
# a random starting configuration in a way where every other step is rejected.
@testset "Move consistency" begin
    ti = 9.0
    tf = 16.0
    n_traj = 16
    temp = TempGrid{n_traj}(ti, tf)
    old_H_variables = zeros(5)
    for (id, (config, ensemble, potential, move_strategy, max_displ)) in
        generate_test_cases(10)
        boundary_condition = config.boundary_condition

        @testset "$id" begin
            mc_state = MCState(temp.t_grid[5], config, ensemble, potential)
            isnothing(max_displ) || (mc_state.max_displ[1] = max_displ)

            true_dist2 = get_distance2_mat(config)
            @test mc_state.dist2_mat == true_dist2

            if potential isa AbstractDimerPotentialB
                true_tan = get_tantheta_mat(config)
                @test mc_state.potential_variables.tan_mat == true_tan
            end
            for i in 1:100
                accept = iseven(i)
                move = mc_move!(mc_state, move_strategy, accept)

                updated_dist2 = mc_state.dist2_mat
                true_dist2 = get_distance2_mat(mc_state.config)
                @test updated_dist2 ≈ true_dist2
                @test issymmetric(updated_dist2)

                if potential isa AbstractDimerPotentialB
                    updated_tan = mc_state.potential_variables.tan_mat

                    true_tan = get_tantheta_mat(mc_state.config)

                    @test updated_tan ≈ true_tan
                    @test issymmetric(updated_tan)
                end

                true_energy = initialise_energy(
                    mc_state.config,
                    true_dist2,
                    mc_state.potential_variables,
                    mc_state.ensemble_variables,
                    potential,
                )[1]
                updated_energy = mc_state.en_tot

                @test updated_energy ≈ true_energy

                # The cached potential variables (tangents, EAM components, RuNNer
                # symmetry functions and atomic energies...) and the total energy must
                # match a state built from scratch. initialise_energy above reuses the
                # cached variables, so it cannot catch stale ones.
                test_cached_variables(mc_state)

                # With these high energy configurations, the energy has a tendency to drift
                # a bit. Resetting it to the correct energy fixes the issue.

                mc_state.en_tot = true_energy
                if typeof(ensemble) === NPT && boundary_condition isa RectangularBC
                    hamiltonian_enthalpy = hamiltonian(mc_state, ensemble)
                    # Determine Enthalpy using energy stored in mc_state
                    current_energy = true_energy
                    current_volume = volume(mc_state.config.boundary_condition)
                    current_xy = mc_state.config.boundary_condition.box_length
                    current_z = mc_state.config.boundary_condition.box_height

                    if i == 1
                        old_H_variables = [
                            current_energy,
                            current_volume,
                            current_xy,
                            current_z,
                            hamiltonian_enthalpy,
                        ]
                        #= if its the first run, we have nothing to compare to. In this
                        case, we just set all the current variables to the old variables
                        and move on to the next iteration.=#
                        continue
                    end
                    enthalpy_change = get_enthalpy_change(
                        current_energy - old_H_variables[1],
                        ensemble,
                        current_volume::Float64,
                        current_xy::Float64,
                        current_z::Float64,
                        old_H_variables[2]::Float64,
                        old_H_variables[3]::Float64,
                        old_H_variables[4]::Float64,
                    )
                    true_enthalpy_change = hamiltonian_enthalpy - old_H_variables[5]
                    # The enthalpy is large (high pressure), so its difference between
                    # steps loses digits to cancellation: scale the tolerance to it.
                    @test true_enthalpy_change ≈ enthalpy_change rtol = sqrt(eps()) atol =
                        1e-13 * abs(hamiltonian_enthalpy)
                    old_H_variables = [
                        current_energy,
                        current_volume,
                        current_xy,
                        current_z,
                        hamiltonian_enthalpy,
                    ]
                    #= Once we've checked the enthalpy for this iteration, we store the
                    variables we need for comparison with the next iteration=#
                end
            end
        end
    end
end
