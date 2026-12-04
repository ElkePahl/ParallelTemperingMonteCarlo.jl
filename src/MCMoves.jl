module MCMoves

export MoveStrategy, mc_move!

using StaticArrays

using ..MCStates
using ..BoundaryConditions
using ..Configurations
using ..Ensembles
using ..EnergyEvaluation
using ..CustomTypes

"""
    MoveStrategy(move1 => weight1, move2 => weight2, ...)

Used to (randomly) select moves on each MC cycle. Each `move` is an [`AbstractMove`](@ref)
and the weight is an integer weight that corresponds to the probability of picking that
move. For example a move strategy that (on average) performs 30 atom displacements and 1
volume change per cycle is constructed as
```julia
MoveStrategy(AtomDisplacement() => 30, VolumeChange() => 1)
```

## See also

[`AbstractMove`](@ref), [`AtomDisplacement`](@ref), [`AtomSwap`](@ref),
[`VolumeChange`](@ref).
"""
struct MoveStrategy{N,T<:Tuple}
    moves::T
    weights::NTuple{N,Int}
end
function MoveStrategy(pairs...)
    moves = Tuple(first.(pairs))
    weights = Tuple(Int.(last.(pairs)))

    return MoveStrategy(moves, weights)
end

function MoveStrategy(ensemble::NVT; kwargs...)
    return MoveStrategy(AtomDisplacement(; kwargs...) => ensemble.n_atom_moves)
end
function MoveStrategy(ensemble::NPT; kwargs...)
    n_atoms = ensemble.n_atoms
    return MoveStrategy(
        AtomDisplacement(; kwargs...) => ensemble.n_atom_moves,
        VolumeChange(; separated=ensemble.separated_volume) => ensemble.n_volume_moves,
    )
end
function MoveStrategy(ensemble::NNVT; kwargs...)
    return MoveStrategy(
        AtomDisplacement(; kwargs...) => ensemble.n_atom_moves,
        AtomSwap() => ensemble.n_atom_swaps,
    )
end
Base.length(ms::MoveStrategy) = sum(ms.weights)

"""
    mc_move!(mc_state::MCState, move_strat::MoveStrategy)

Basic move for one `mc_state` according to a `move_strat` dictating the types of moves allowed.
- Generates either a move of an appropriate type, see [`generate_move!`](@ref).
- Calculates energy based on the potential and new move, see [`get_energy!`](@ref).
- Tests acceptance and swaps if relevant, see [`metropolis_probability`](@ref) and
  [`swap_config!`](@ref).
"""
function mc_move!(mc_state::MCState, move_strat::MoveStrategy, accept=nothing)
    selected = rand(1:length(move_strat))
    mc_state.ensemble_variables.index = selected
    return _perform_move!(
        mc_state, move_strat.moves, move_strat.weights, selected, false, accept
    )
end
@inline _perform_move!(_, ::Tuple{}, ::Tuple{}, _, _, _) = false
@inline function _perform_move!(mc_state, (m, ms...), (w, ws...), selected, done, accept)
    selected -= w
    if !done && selected ≤ 0
        return mc_move!(m, mc_state, accept) |
               _perform_move!(mc_state, ms, ws, selected, true, accept)
    else
        return _perform_move!(mc_state, ms, ws, selected, false, accept)
    end
end

@inline function mc_move!(move, mc_state, accept)
    generate_move!(move, mc_state)
    get_energy!(move, mc_state)
    prob = metropolis_probability(move, mc_state)
    if isnan(prob)
        error("metropolis probability NaN!")
    elseif isnothing(accept) && rand() ≤ metropolis_probability(move, mc_state)
        swap_config!(move, mc_state)
        return true
    elseif isnothing(accept)
        return false
    elseif accept
        swap_config!(move, mc_state)
        return true
    else
        return false
    end
end

"""
    abstract type AbstractMove end

Abstract type representing moves. Each move must implement the following
- [`generate_move!(::AbstractMove, ::MCState)`](@ref)
- [`get_energy!(::AbstractMove, ::MCState)`](@ref)
- [`metropolis_probability(::AbstractMove, ::MCState)`](@ref)
- [`swap_config!(::AbstractMove, ::MCState)`](@ref)

Currently supported move types:
- [`AtomDisplacement`](@ref)
- [`AtomSwap`](@ref)
- [`VolumeChange`](@ref)
"""
abstract type AbstractMove end

"""
    generate_move!(::AbstractMove, ::MCState)

Prepare a move according to the [`AbstractMove`](@ref) provided.
"""
generate_move!

"""
    get_energy!(::AbstractMove, ::MCState)

Get the energy after performing the trial move that was set up by [`generate_move!`](@ref).

This function must be called _after_ [`generate_move!`](@ref).
"""
get_energy!

"""
    metropolis_probability(::AbstractMove, ::MCState)

Get the probability of accepting the trial move set up by [`generate_move!`](@ref) and
[`get_energy!`](@ref).

This function must be called _after_ [`generate_move!`](@ref) and [`get_energy!`](@ref).
"""
metropolis_probability

"""
    swap_config!(::AbstractMove, ::MCState)

Accept the trial move that was set up by [`generate_move!`](@ref), [`get_energy!`](@ref).

This function must be called _after_ [`generate_move!`](@ref) and [`get_energy!`](@ref).
"""
swap_config!

"""
    AtomDisplacement(; gaussian=false, scaled=false) <: AbstractMove

An [`AbstractMove`](@ref) that moves a single atom. For a MC state `mc_state`, the move's
max move size is determined by `mc_state.max_displ[1]`.

## Keyword argument
- `gaussian=false`: if set to `true`, displacements are picked from a normal distribution.
- `scaled=false`: if set to `true`, displacements are scaled to the box dimensions
  (applicable to configurations with [`RectangularBC`](@ref) and [`RhombicBC`](@ref) only).
"""
struct AtomDisplacement{G,S} <: AbstractMove end
AtomDisplacement(; gaussian=false, scaled=false) = AtomDisplacement{gaussian,scaled}()

function scale_delta_move(
    ::AtomDisplacement{gaussian,true}, boundary::Union{RectangularBC,RhombicBC}, max_displ
) where {gaussian}
    if gaussian
        relative = @SVector(randn(3))
    else
        relative = 2@SVector(rand(3)) .- 1
    end

    return SVector(
        (2rand() - 1) * max_displ * boundary.box_length,
        (2rand() - 1) * max_displ * boundary.box_length,
        (2rand() - 1) * max_displ * boundary.box_height,
    )
end
function propose_delta_move(
    ::AtomDisplacement{true,true}, boundary::Union{RectangularBC,RhombicBC}, max_displ
)
    return SVector(
        randn() * max_displ * boundary.box_length,
        randn() * max_displ * boundary.box_length,
        randn() * max_displ * boundary.box_height,
    )
end

function generate_move!(
    ::AtomDisplacement{gaussian,scaled}, mc_state::MCState
) where {gaussian,scaled}
    initial_position = mc_state.config[mc_state.ensemble_variables.index]
    max_displacement = mc_state.max_displ[1] # <- move variables?
    boundary_condition = mc_state.config.boundary_condition

    num_attempts = 0
    trial_position = nothing
    move_is_valid = false

    while !move_is_valid
        num_attempts += 1
        num_attempts ≥ 100 && error("Error: too many moves out of bounds")
        num_attempts == 50 && recentre!(mc_state.config)

        if gaussian
            rel_delta_move = @SVector(randn(3))
        else
            rel_delta_move = 2@SVector(rand(3)) .- 1
        end
        if scaled && !ismissing(box_size(boundary_condition))
            delta_move = max_displacement * rel_delta_move .* box_size(boundary_condition)
        else
            delta_move = max_displacement * rel_delta_move
        end

        trial_position = initial_position + delta_move
        trial_position = check_boundary(boundary_condition, trial_position)

        move_is_valid = !isnothing(trial_position)
    end
    mc_state.ensemble_variables.trial_move = trial_position

    # TODO: put me in potential variables?
    for (i, b) in enumerate(mc_state.config)
        mc_state.new_dist2_vec[i] = distance2(
            mc_state.ensemble_variables.trial_move, b, boundary_condition
        )
    end
    mc_state.new_dist2_vec[mc_state.ensemble_variables.index] = 0.0
    return mc_state
end

"""
    AtomSwap() <: AbstractMove

An [`AbstractMove`](@ref) that swaps two atoms in a configuration. Currently only works with
the [`NNVT`](@ref) ensemble.
"""
struct AtomSwap <: AbstractMove end

function generate_move!(::AtomSwap, mc_state::MCState)
    N1, N2 = mc_state.ensemble.n_atoms
    i1, i2 = rand(1:N1), N1 + rand(1:N2)
    mc_state.ensemble_variables.swap_indices = SVector{2}(i1, i2)
    return mc_state
end

"""
    VolumeChange(; separated_volume=false, max_asymmetry=0.1) <: AbstractMove

An [`AbstractMove`](@ref) that changes the volume of the configuration. Only works with the
[`NPT`](@ref) ensemble. For a MC state `mc_state`,the maximum size of the change is
controlled by `mc_state.max_displ[2]`. The maximum size of the configuration is controlled
by `mc_state.max_boxlength` and `mc_state.max_boxheight`.

## Keyword arguments
- `separated_volume`: if true, allow for separate moves in the `xy` and `z`-directions. The
  separated moves are controlled by `mc_state.max_displ[3]` (in `xy`) and
  `mc_state.max_displ[4]` (in `z`).
- `max_asymmetry`: controls how asymmetric the configuration is allowed to become. It limits
  the ratio between box length and box height to ``R/(1 + max_asymmetry)``and ``R (1 +
  max_asymmetry)``, where ``R`` is the length to height ratio of the initial configuration.
"""
struct VolumeChange{separated} <: AbstractMove
    max_asymmetry::Float64
end
VolumeChange(; separated=false, max_asymmetry=0.1) = VolumeChange{separated}(max_asymmetry)

function generate_move!(::VolumeChange{false}, mc_state)
    scale = exp((rand() - 0.5) * mc_state.max_displ[2] / 3)
    trial_config = scale_xyz(mc_state.config, scale)

    if trial_config.boundary_condition.box_length > mc_state.max_boxlength
        mc_state.ensemble_variables.volume_move_rejected = true
    else
        mc_state.ensemble_variables.volume_move_rejected = false
        mc_state.ensemble_variables.trial_config = trial_config
        if mc_state.potential_variables isa DimerPotentialBVariables
            mc_state.potential_variables.new_tan_mat .= mc_state.potential_variables.tan_mat
        end

        # Recalculating the distance matrix is necessary even on uniform moves. scaling it
        # can cause numerical issues.
        get_distance2_mat!(
            mc_state.ensemble_variables.new_dist2_mat,
            mc_state.ensemble_variables.trial_config,
        )
    end
    return nothing
end

function generate_move!(vol_move::VolumeChange{true}, mc_state)
    # z-direction with probability 1/3, xy-direction with probability 2/3
    if rand(1:3) > 1
        mc_state.ensemble_variables.xy_or_z = 1
        scale = exp((rand() - 0.5) * mc_state.max_displ[3] / 2)
        trial_config = scale_xy(mc_state.config, scale)
    else
        mc_state.ensemble_variables.xy_or_z = 2
        scale = exp((rand() - 0.5) * mc_state.max_displ[4])
        trial_config = scale_z(mc_state.config, scale)
    end

    if !is_box_size_allowed(
        trial_config, mc_state.max_boxlength, mc_state.max_boxheight, vol_move.max_asymmetry
    )
        mc_state.ensemble_variables.volume_move_rejected = true
    else
        mc_state.ensemble_variables.volume_move_rejected = false
        mc_state.ensemble_variables.trial_config = trial_config
        if mc_state.potential_variables isa DimerPotentialBVariables
            get_tantheta_mat!(
                mc_state.potential_variables.new_tan_mat,
                mc_state.ensemble_variables.trial_config,
            )
        end
        get_distance2_mat!(
            mc_state.ensemble_variables.new_dist2_mat,
            mc_state.ensemble_variables.trial_config,
        )
    end
    return nothing
end

function is_box_size_allowed(trial_config, max_length, max_height, max_asymmetry)
    bc = trial_config.boundary_condition
    r0 = max_length / max_height
    ratio = bc.box_length / bc.box_height
    return bc.box_length ≤ max_length &&
           bc.box_height ≤ max_height &&
           r0 / (1 + max_asymmetry) ≤ ratio ≤ r0 * (1 + max_asymmetry)
end

"""
    metropolis_probability(::AbstractMove, mc_state)

Get the probability of accepting a given move. This must be called after
[`generate_move!`](@ref).
"""
function metropolis_probability(::Union{AtomDisplacement,AtomSwap}, mc_state)
    delta_energy = mc_state.new_en - mc_state.en_tot
    return min(exp(-delta_energy * mc_state.beta), 1.0)
end
function metropolis_probability(::VolumeChange{false}, mc_state)
    mc_state.ensemble_variables.volume_move_rejected && return 0.0 # move was invalid

    ensemble = mc_state.ensemble::NPT

    old_volume = volume(mc_state.config.boundary_condition)
    new_volume = volume(mc_state.ensemble_variables.trial_config.boundary_condition)
    old_length = mc_state.config.boundary_condition.box_length
    new_length = mc_state.ensemble_variables.trial_config.boundary_condition.box_length
    delta_energy = mc_state.new_en - mc_state.en_tot
    delta_h = delta_energy + ensemble.pressure * (new_volume - old_volume)
    probability = exp(
        -delta_h * mc_state.beta + (ensemble.n_atoms + 1) * log(new_volume / old_volume)
    )
    return min(probability, 1.0)
end
function metropolis_probability(::VolumeChange{true}, mc_state)
    mc_state.ensemble_variables.volume_move_rejected && return 0.0 # move was invalid

    ensemble = mc_state.ensemble::NPT

    reference_length = ensemble.reference_length
    old_bc = mc_state.config.boundary_condition
    new_bc = mc_state.ensemble_variables.trial_config.boundary_condition

    delta_energy = mc_state.new_en - mc_state.en_tot
    old_volume = volume(old_bc)
    new_volume = volume(new_bc)
    old_xy = old_bc.box_length
    old_z = old_bc.box_height
    new_xy = new_bc.box_length
    new_z = new_bc.box_height
    σ = ensemble.stress_tensor

    if !iszero(reference_length) && !iszero(σ)
        delta_h =
            delta_energy +
            ensemble.pressure * (new_volume - old_volume) +
            reference_length *
            (σ[1] * (new_xy^2 - old_xy^2) + σ[2] * (new_z^2 - old_z^2) / 2)
    else
        delta_h = delta_energy + ensemble.pressure * (new_volume - old_volume)
    end

    probability = exp(
        -delta_h * mc_state.beta +
        ensemble.n_atoms * log(new_volume / old_volume) +
        log((new_xy * new_z) / (old_xy * old_z)),
    )
    return min(probability, 1.0)
end

"""
    get_energy!(::AbstractMove, mc_state)

Update the energy `mc_state.en_new` according to the move.
"""
function get_energy!(::AtomDisplacement, mc_state)
    return mc_state.new_en = energy_update!(
        mc_state.ensemble_variables,
        mc_state.config,
        mc_state.potential_variables,
        mc_state.dist2_mat,
        mc_state.new_dist2_vec,
        mc_state.en_tot,
        mc_state.potential,
    )
end
function get_energy!(::AtomSwap, mc_state)
    return mc_state.new_en = swap_energy_update(
        mc_state.ensemble_variables,
        mc_state.config,
        mc_state.potential_variables,
        mc_state.dist2_mat,
        mc_state.en_tot,
        mc_state.potential,
    )
end
function get_energy!(::VolumeChange, mc_state)
    if !mc_state.ensemble_variables.volume_move_rejected
        return mc_state.new_en = dimer_energy_config(
            mc_state.ensemble_variables.trial_config,
            mc_state.ensemble_variables.new_dist2_mat,
            mc_state.potential_variables,
            mc_state.potential;
            new=true,
        )
    end
end

function swap_config!(::AtomDisplacement, mc_state)
    atom_index = mc_state.ensemble_variables.index
    mc_state.config[atom_index] = mc_state.ensemble_variables.trial_move
    mc_state.dist2_mat[atom_index, :] = mc_state.new_dist2_vec
    mc_state.dist2_mat[:, atom_index] = mc_state.new_dist2_vec
    mc_state.en_tot, mc_state.new_en = mc_state.new_en, mc_state.en_tot
    mc_state.count_atom[1] += 1
    mc_state.count_atom[2] += 1

    return swap_vars!(atom_index, mc_state.potential_variables)
end
function swap_config!(::AtomSwap, mc_state)
    i, j = mc_state.ensemble_variables.swap_indices

    #swap energy and positions
    mc_state.en_tot, mc_state.new_en = mc_state.new_en, mc_state.en_tot
    mc_state.config[i], mc_state.config[j] = mc_state.config[j], mc_state.config[i]

    #swap dist2mat
    dist2_mat = mc_state.dist2_mat
    dist2_mat[i, :], dist2_mat[j, :] = dist2_mat[j, :], dist2_mat[i, :]
    dist2_mat[:, i], dist2_mat[:, j] = dist2_mat[:, j], dist2_mat[:, i]
    dist2_mat[i, i], dist2_mat[j, j] = 0.0, 0.0

    #swap fmat
    f_matrix = mc_state.potential_variables.f_matrix
    f_matrix[i, :], f_matrix[j, :] = f_matrix[j, :], f_matrix[i, :]
    f_matrix[:, i], f_matrix[:, j] = f_matrix[:, j], f_matrix[:, i]
    f_matrix[i, i], f_matrix[j, j] = 1.0, 1.0

    #swap en_atom_vec and gmat
    pot_vars = mc_state.potential_variables
    return pot_vars.en_atom_vec, pot_vars.new_en_atom = pot_vars.new_en_atom,
    pot_vars.en_atom_vec
end
function swap_config!(::VolumeChange{separated}, mc_state) where {separated}
    mc_state.ensemble_variables.volume_move_rejected && return nothing

    trial_config = mc_state.ensemble_variables.trial_config

    # TODO: swap instead of copying
    mc_state.config = deepcopy(trial_config)
    mc_state.dist2_mat .= mc_state.ensemble_variables.new_dist2_mat

    # if xy_or_z == 0, tangents don't change.
    if mc_state.potential isa AbstractDimerPotentialB && separated
        mc_state.potential_variables.tan_mat .= mc_state.potential_variables.new_tan_mat
    end

    mc_state.en_tot = mc_state.new_en
    if mc_state.ensemble_variables.xy_or_z == 0
        mc_state.count_vol[1] += 1
        mc_state.count_vol[2] += 1
    elseif mc_state.ensemble_variables.xy_or_z == 1
        mc_state.count_vol_xy[1] += 1
        mc_state.count_vol_xy[2] += 1
    else
        mc_state.count_vol_z[1] += 1
        mc_state.count_vol_z[2] += 1
    end
    return nothing
end

# THIS IS A BIT MESSY, FIX IT
function swap_vars!(i_atom::Int, potential_variables::DimerPotentialVariables)
    return nothing
end
function swap_vars!(i_atom::Int, potential_variables::DimerPotentialBVariables)
    potential_variables.tan_mat[i_atom, :] .= potential_variables.new_tan_vec
    potential_variables.tan_mat[:, i_atom] .= potential_variables.new_tan_vec
    return nothing
end
function swap_vars!(i_atom::Int, potential_variables::EmbeddedAtomVariables)
    potential_variables.component_vector, potential_variables.new_component_vector = potential_variables.new_component_vector,
    potential_variables.component_vector
    return nothing
end
function swap_vars!(i_atom::Int, potential_variables::NNPVariables)
    potential_variables.g_matrix, potential_variables.new_g_matrix = potential_variables.new_g_matrix,
    potential_variables.g_matrix

    potential_variables.f_matrix[i_atom, :] = potential_variables.new_f_vec
    potential_variables.f_matrix[:, i_atom] = potential_variables.new_f_vec
    return nothing
end
function swap_vars!(i_atom::Int, potential_variables::NNPVariables2a)
    potential_variables.g_matrix, potential_variables.new_g_matrix = potential_variables.new_g_matrix,
    potential_variables.g_matrix

    potential_variables.f_matrix[i_atom, :] = potential_variables.new_f_vec
    potential_variables.f_matrix[:, i_atom] = potential_variables.new_f_vec
    return nothing
end

end
