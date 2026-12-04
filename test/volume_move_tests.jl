using ParallelTemperingMonteCarlo
using Random, Test, StaticArrays
using ParallelTemperingMonteCarlo.MCMoves:
    VolumeChange, generate_move!, get_energy!, metropolis_probability, mc_move!

const PRESSURE = 101325 * 3.398928944382626e-14

function three_atom_config(bc)
    pos = [SVector(1.0, 2.0, 3.0), SVector(2.0, 4.0, 6.0), SVector(0.0, 1.0, 0.0)]
    return Config(pos, bc)
end
elj_potential() = ELJPotentialEven{2}([-2.0, 1.0])

box_length(conf) = conf.boundary_condition.box_length
box_height(conf) = conf.boundary_condition.box_height

@testset "Isotropic volume move: cubic box" begin
    conf = three_atom_config(CubicBC(10.0))
    state = MCState(10.0, conf, NPT(3, PRESSURE), elj_potential())
    max_v = state.max_displ[2]

    for _ in 1:200
        generate_move!(VolumeChange(), state)
        ev = state.ensemble_variables
        @test !ev.volume_move_rejected  # default max_boxlength is 1.8 × the box length

        scale = box_length(ev.trial_config) / box_length(conf)
        @test exp(-max_v / 6) ≤ scale ≤ exp(max_v / 6)
        @test ev.trial_config[1] ≈ conf[1] * scale
        @test ev.trial_config[2] ≈ conf[2] * scale
        @test ev.new_dist2_mat ≈ get_distance2_mat(ev.trial_config)
    end

    # The full move (energy, acceptance, swap) runs and keeps the state consistent.
    for _ in 1:200
        mc_move!(VolumeChange(), state, nothing)
        @test state.dist2_mat ≈ get_distance2_mat(state.config)
        @test isfinite(state.en_tot)
    end
end

@testset "Isotropic volume move: rhombic box scales length and height together" begin
    conf = three_atom_config(RhombicBC(10.0, 8.0))
    state = MCState(10.0, conf, NPT(3, PRESSURE), elj_potential())

    for _ in 1:200
        generate_move!(VolumeChange(), state)
        trial = state.ensemble_variables.trial_config
        @test box_length(trial) / box_length(conf) ≈ box_height(trial) / box_height(conf)
    end
end

@testset "scale_xy and scale_z on positions" begin
    pos = [SVector(1.0, 2.0, 3.0), SVector(2.0, 4.0, 6.0), SVector(0.0, 1.0, 0.0)]
    @test scale_xy(pos, 2.0) ==
        [SVector(2.0, 4.0, 3.0), SVector(4.0, 8.0, 6.0), SVector(0.0, 2.0, 0.0)]
    @test scale_z(pos, 2.0) ==
        [SVector(1.0, 2.0, 6.0), SVector(2.0, 4.0, 12.0), SVector(0.0, 1.0, 0.0)]
end

function dimer_potential_b()
    a = [0.0005742, -0.4032, -0.2101, -0.0595, 0.0606, 0.1608]
    b = [-0.01336, -0.02005, -0.1051, -0.1268, -0.1405, -0.1751]
    c = [-0.1132, -1.5012, 35.6955, -268.7494, 729.7605, -583.4203]
    return ELJPotentialB{6}(a, b, c)
end

@testset "ELJPotentialB initial state in a rhombic NPT box" begin
    conf = three_atom_config(RhombicBC(10.0, 10.0))
    state = MCState(10.0, conf, NPT(3, PRESSURE, true), dimer_potential_b())

    @test state.potential_variables.tan_mat[1, 2] ≈ 0.7453559924999299
    @test state.potential_variables.tan_mat[1, 3] ≈ 0.47140452079103173
    @test state.potential_variables.tan_mat ≈ get_tantheta_mat(state.config)
    @test state.en_tot ≈ -0.00016263185592172208
end

@testset "Separated volume move: labels, scaling and trial state ($name)" for (name, pot) in
                                                                              (
    ("ELJPotentialEven", elj_potential()), ("ELJPotentialB", dimer_potential_b())
)
    conf = three_atom_config(RhombicBC(10.0, 10.0))
    ensemble = NPT(3, PRESSURE, true)
    state = MCState(10.0, conf, ensemble, pot)
    n_moves = 3000
    n_z = 0

    for i in 1:n_moves
        generate_move!(VolumeChange(; separated=true), state)
        ev = state.ensemble_variables
        ev.volume_move_rejected && continue
        trial = ev.trial_config
        scale_l = box_length(trial) / box_length(conf)
        scale_h = box_height(trial) / box_height(conf)

        # Every position is scaled by the box's own factors: x and y by the length,
        # z by the height.
        for (new, old) in zip(trial.positions, conf.positions)
            @test new ≈ SVector(old[1] * scale_l, old[2] * scale_l, old[3] * scale_h)
        end

        if ev.xy_or_z == 1      # xy move: length changes, height doesn't
            @test scale_l ≠ 1.0
            @test scale_h == 1.0
        elseif ev.xy_or_z == 2  # z move: height changes, length doesn't
            n_z += 1
            @test scale_l == 1.0
            @test scale_h ≠ 1.0
        else
            @test false  # separated moves must be labelled 1 or 2
        end

        # The trial distances (and tangents, for the dimer potential) are those of the
        # trial box, and the trial energy matches a from-scratch evaluation. Checking
        # the energy every move is slow, so do it for the first 200.
        @test ev.new_dist2_mat ≈ get_distance2_mat(trial)
        if pot isa ELJPotentialB
            @test state.potential_variables.new_tan_mat ≈ get_tantheta_mat(trial)
        end
        if i ≤ 200
            get_energy!(VolumeChange(; separated=true), state)
            @test state.new_en ≈ MCState(10.0, trial, ensemble, pot).en_tot
        end
    end

    # z moves should make up about 1/3 of the moves; the standard deviation of the
    # fraction is about 0.009 for 3000 moves.
    @test 0.29 < n_z / n_moves < 0.38
end

@testset "Volume move rejected beyond max_boxlength" begin
    conf = three_atom_config(CubicBC(10.0))
    # max_boxlength equals the current length: every expanding move must be rejected.
    state = MCState(10.0, conf, NPT(3, PRESSURE), elj_potential(); max_boxlength=10.0)
    n_rejected = 0

    # Only proposals that would expand the box past max_boxlength are rejected.
    for _ in 1:200
        generate_move!(VolumeChange(), state)
        ev = state.ensemble_variables
        if ev.volume_move_rejected
            n_rejected += 1
            get_energy!(VolumeChange(), state)
            @test metropolis_probability(VolumeChange(), state) == 0.0
        else
            @test box_length(ev.trial_config) ≤ 10.0
        end
    end
    @test n_rejected > 0

    # Even a forced acceptance must not apply a rejected move. Start each trial from the
    # original box, so roughly half of the proposals (the expanding ones) are rejected.
    n_forced_rejected = 0
    for _ in 1:200
        state = MCState(10.0, conf, NPT(3, PRESSURE), elj_potential(); max_boxlength=10.0)
        old_config = deepcopy(state.config)
        old_dist2 = copy(state.dist2_mat)
        old_en = state.en_tot

        mc_move!(VolumeChange(), state, true)

        if state.ensemble_variables.volume_move_rejected
            n_forced_rejected += 1
            @test box_length(state.config) == box_length(old_config)
            @test state.config.positions == old_config.positions
            @test state.dist2_mat == old_dist2
            @test state.en_tot == old_en
        else
            @test box_length(state.config) < box_length(old_config)  # shrinking move applied
        end
    end
    @test n_forced_rejected > 0
end

@testset "Separated volume move rejected beyond max_asymmetry" begin
    conf = three_atom_config(RhombicBC(10.0, 10.0))
    state = MCState(10.0, conf, NPT(3, PRESSURE, true), elj_potential())
    # The box starts at the reference ratio, so with a tiny tolerance every step that
    # changes the ratio is out of bounds.
    move = VolumeChange(; separated=true, max_asymmetry=1e-9)

    for _ in 1:200
        generate_move!(move, state)
        @test state.ensemble_variables.volume_move_rejected
        @test metropolis_probability(move, state) == 0.0
    end
end
