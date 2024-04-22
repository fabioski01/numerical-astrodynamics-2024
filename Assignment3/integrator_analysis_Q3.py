'''
Copyright (c) 2010-2020, Delft University of Technology
All rigths reserved

This file is part of the Tudat. Redistribution and use in source and
binary forms, with or without modification, are permitted exclusively
under the terms of the Modified BSD license. You should have received
a copy of the license with this file. If not, please or visit:
http://tudat.tudelft.nl/LICENSE.
'''


import os
from integrator_analysis_helper_functions import *
import matplotlib.pyplot as plt
import numpy as np
from tudatpy.util import result2array
import tudatpy.kernel.astro.element_conversion

current_directory = os.getcwd( )

spice.load_standard_kernels()
spice.load_kernel( current_directory + "/juice_mat_crema_5_1_150lb_v01.bsp" );

bodies = create_bodies( )

# Define list of integrator tolerances
integration_tolerances = [1.0E-12, 1.0E-10, 1.0E-8, 1.0E-6]
# INPUTS
dt_flyby = 64.0 # CALLISTO
dt_GCO500 = 64.0 # GANYMEDE
lagrange_interp_order = 8
# My Student Number 5943183 -> ABCDxxx -> D=4 -> RKF5(6) integrator
ref_dt_list = [dt_flyby, dt_GCO500]

##############################################
### PART A ###################################
##############################################

# Setup for norm of differences plots
fig_diff, axes_diff = plt.subplots(nrows=1, ncols=2, figsize=(12, 7))
# fig_diff.suptitle(r'$\epsilon_r(t;\Delta t) \approx r(t;\Delta t) - \bar r(t)$')

# Iterate over the mission phases
for current_phase in range(len(central_bodies_per_phase)):
    ref_dt = ref_dt_list[current_phase]

    # Create initial state and time
    current_phase_start_time = initial_times_per_phase[current_phase]
    current_phase_end_time = current_phase_start_time + propagation_times_per_phase[current_phase]

    # Define central body of propagation
    current_central_body = central_bodies_per_phase[current_phase]

    # for plotting
    ax_diff = axes_diff[current_phase]
    ax_diff.set_title(current_central_body)

    # Define termination conditions (enforce exact termination time)
    termination_condition = propagation_setup.propagator.time_termination(
        current_phase_end_time,
        terminate_exactly_on_final_condition=True)

    # Create acceleration models for perturbed case
    perturbed_acceleration_models = get_perturbed_accelerations(current_central_body, bodies)

    # Define integrator settings for benchmark # needed for propagator settings
    benchmark_integrator_settings = get_fixed_step_size_integrator_settings(
        current_phase_start_time, ref_dt)

    # variable step size integrator settings moved later

    # Retrieve JUICE initial state # needed for propagator settings
    initial_state = spice.get_body_cartesian_state_at_epoch(
        target_body_name="JUICE",
        observer_body_name=current_central_body,
        reference_frame_name=global_frame_orientation,
        aberration_corrections="NONE",
        ephemeris_time=current_phase_start_time
    )

    # also for propagator settings
    bodies_to_propagate = ['JUICE']

    # Create propagator settings for perturbed case
    perturbed_propagator_settings = propagation_setup.propagator.translational(
        [current_central_body],
        perturbed_acceleration_models,
        bodies_to_propagate,
        initial_state,
        current_phase_start_time,
        benchmark_integrator_settings,
        termination_condition
    )

    # Propagate benchmark dynamics
    benchmark_dynamics_simulator = numerical_simulation.create_dynamics_simulator(
        bodies, perturbed_propagator_settings)

    # Create interpolator for benchmark results
    interpolator_settings = interpolators.lagrange_interpolation(lagrange_interp_order)
    benchmark_interpolator = interpolators.create_one_dimensional_vector_interpolator(
        benchmark_dynamics_simulator.state_history, interpolator_settings)

    # Perform integration of dynamics with different tolerances
    for current_tolerance in integration_tolerances:
        # Define integrator step settings
        initial_time_step = 10.0
        minimum_step_size = 1.0E-16
        maximum_step_size = np.inf

        # Retrieve coefficient set
        coefficient_set = propagation_setup.integrator.CoefficientSets.rkf_56

        # Create integrator settings (for variable-step size integrator settings)
        step_size_control_settings = (propagation_setup.integrator.step_size_control_elementwise_scalar_tolerance
                                      (current_tolerance, current_tolerance, safety_factor=0.8))
        # (for variable-step size integrator settings)
        step_size_validation_settings = propagation_setup.integrator.step_size_validation(minimum_step_size,
                                                                                          maximum_step_size)
        # (for variable-step size integrator settings)
        variable_step_integrator_settings = propagation_setup.integrator.runge_kutta_variable_step(
            initial_time_step, coefficient_set, step_size_control_settings,
            step_size_validation_settings)

        # Create variable step-size integrator settings (for propagator)
        integrator_settings = propagation_setup.integrator.runge_kutta_variable_step(
            initial_time_step, coefficient_set, step_size_control_settings,
            step_size_validation_settings)

        # Create variable step-size propagator settings (for dynamics)
        variable_step_propagator_settings = propagation_setup.propagator.translational(
            [current_central_body],
            perturbed_acceleration_models,
            bodies_to_propagate,
            initial_state,
            current_phase_start_time,
            integrator_settings,
            termination_condition
        )

        # Define output file name
        file_output_identifier = "Q3_tolerance_index_" + str(
            integration_tolerances.index(current_tolerance)) + "_phase_index" + str(current_phase)

        # Propagate dynamics for perturbed and unperturbed case
        perturbed_dynamics_simulator = numerical_simulation.create_dynamics_simulator(bodies,
                                                                                      variable_step_propagator_settings)

        state_history_PORCODIO = perturbed_dynamics_simulator.state_history

        write_propagation_results_and_benchmark_difference_to_file(perturbed_dynamics_simulator, file_output_identifier,
                                                                   benchmark_interpolator)

        benchmark_difference = get_difference_wrt_benchmarks(state_history_PORCODIO, benchmark_interpolator)

        data_dictionary = benchmark_difference
        data = result2array(data_dictionary)
        time = data[:, 0]
        lower_time_limit = time[0] + 3 * ref_dt
        upper_time_limit = time[-1] - 3 * ref_dt
        cleaned_data = data[(data[:, 0] > lower_time_limit) &
                            (data[:, 0] < upper_time_limit)]
        cleaned_time = cleaned_data[:, 0]
        err_pos = np.linalg.norm(cleaned_data[:, 1:4], axis=1)
        cleaned_time_relative = (cleaned_time - cleaned_time[0]) / 3600

        ax_diff.plot(cleaned_time_relative, err_pos, label=f'{current_tolerance}', linestyle='--')

    ax_diff.legend(title="Tolerance")
    ax_diff.set_xlabel('Time [hr]')
    ax_diff.set_ylabel(r'$\|\epsilon_r(t)\|$ [m]')
    ax_diff.grid(True)
    ax_diff.set_yscale('log')

plt.show()


##############################################
### PART B ###################################
##############################################

def dat_to_array(name):
    with open(name, 'r') as file:
        data_array = file.readlines()

    n = len(data_array)
    m = len(data_array[0].split())
    array = np.zeros((n, m))
    for ii in range(n):
        array[ii, :] = data_array[ii].split()

    return array


# Setup for plots
fig_diff, axes_diff = plt.subplots(nrows=1, ncols=2, figsize=(12, 7))
# fig_diff.suptitle(r'$\Delta t (t)$')

# Flyby Callisto

axes_diff[0].set_title('Callisto fly-by (full arc)')

for i in range(len(integration_tolerances)):
    file_output_identifier = ("SimulationOutput/Q3_tolerance_index_"
                              + str(i) +
                              '_phase_index0_numerical_states.dat')
    data = dat_to_array(file_output_identifier)
    time = data[:, 0]
    time_relative = (time - time[0]) / 3600
    dt = np.diff(time)

    axes_diff[0].plot(time_relative[1:], dt, label=f'{integration_tolerances[i]}', linestyle='--')
axes_diff[0].legend(title="Tolerance")
axes_diff[0].set_xlabel('Time [hr]')
axes_diff[0].set_ylabel(r'$\Delta t$ [s]')
axes_diff[0].grid(True)
axes_diff[0].set_yscale('log')

# GCO500 Ganymede
# ax_diff = axes_diff[current_phase]
axes_diff[1].set_title('Ganymede GCO500 (one single full orbit of JUICE)')
# Retrieve JUICE initial state
initial_state = spice.get_body_cartesian_state_at_epoch(
    target_body_name="JUICE",
    observer_body_name='Ganymede',
    reference_frame_name=global_frame_orientation,
    aberration_corrections="NONE",
    ephemeris_time=initial_times_per_phase[1]
)
mu_ganymede = bodies.get_body('Ganymede').gravitational_parameter
keplerian_elements_gany = (tudatpy.kernel.astro.element_conversion.
                           cartesian_to_keplerian(initial_state, mu_ganymede))
T_orbit_ganymede = 2 * np.pi * np.sqrt(keplerian_elements_gany[0] ** 3 / mu_ganymede)

for i in range(len(integration_tolerances)):
    file_output_identifier = ("SimulationOutput/Q3_tolerance_index_"
                              + str(i) +
                              '_phase_index1_numerical_states.dat')
    data = dat_to_array(file_output_identifier)
    shift = 3600 * 4
    t_min = data[0, 0] + shift
    t_max = data[0, 0] + shift + T_orbit_ganymede
    time = (data[(data[:, 0] >= t_min) & (data[:, 0] <= t_max)])[:, 0]
    time_relative = (time - data[0, 0]) / 3600
    dt = np.diff(time)

    axes_diff[1].plot(time_relative[1:], dt, label=f'{integration_tolerances[i]}', linestyle='--')

axes_diff[1].legend(title="Tolerance")
axes_diff[1].set_xlabel('Time [hr]')
axes_diff[1].set_ylabel(r'$\Delta t$ [s]')
axes_diff[1].grid(True)
axes_diff[1].set_yscale('log')

plt.show()

##############################################
### PART D ###################################
##############################################

safety_factor_d = 0.8  # (float. default = 0.8) – Safety factor for step size control K. It is multiplied with Delta t rec
minimum_factor_increase_d = 0.1  # minimum_factor_increase (float, default = 0.1) – Minimum permissible value for Delta t reccomended / Delta t current
maximum_factor_increase_d = 4.0  # maximum_factor_increase (float, default = 4.0) – Maximum permissible value for Delta t reccomended / Delta t current
multiplier_rel_err_tol = 0.01
multiplier_abs_err_tol = 1000
# Setup for norm of differences plots
fig_diff, axes_diff = plt.subplots(nrows=1, ncols=2, figsize=(12, 7))
# fig_diff.suptitle(r'$\epsilon_r(t;\Delta t) \approx r(t;\Delta t) - \bar r(t)$')

# Iterate over the mission phases
for current_phase in range(len(central_bodies_per_phase)):
    ref_dt = ref_dt_list[current_phase]

    # Create initial state and time
    current_phase_start_time = initial_times_per_phase[current_phase]
    current_phase_end_time = current_phase_start_time + propagation_times_per_phase[current_phase]

    # Define central body of propagation
    current_central_body = central_bodies_per_phase[current_phase]

    # for plotting
    ax_diff = axes_diff[current_phase]
    ax_diff.set_title(current_central_body)

    # Define termination conditions (enforce exact termination time)
    termination_condition = propagation_setup.propagator.time_termination(
        current_phase_end_time,
        terminate_exactly_on_final_condition=True)

    # Create acceleration models for perturbed case
    perturbed_acceleration_models = get_perturbed_accelerations(current_central_body, bodies)

    # Define integrator settings for benchmark # needed for propagator settings
    benchmark_integrator_settings = get_fixed_step_size_integrator_settings(
        current_phase_start_time, ref_dt)

    # variable step size integrator settings moved later

    # Retrieve JUICE initial state # needed for propagator settings
    initial_state = spice.get_body_cartesian_state_at_epoch(
        target_body_name="JUICE",
        observer_body_name=current_central_body,
        reference_frame_name=global_frame_orientation,
        aberration_corrections="NONE",
        ephemeris_time=current_phase_start_time
    )

    # also for propagator settings
    bodies_to_propagate = ['JUICE']

    # Create propagator settings for perturbed case
    perturbed_propagator_settings = propagation_setup.propagator.translational(
        [current_central_body],
        perturbed_acceleration_models,
        bodies_to_propagate,
        initial_state,
        current_phase_start_time,
        benchmark_integrator_settings,
        termination_condition
    )

    # Propagate benchmark dynamics
    benchmark_dynamics_simulator = numerical_simulation.create_dynamics_simulator(
        bodies, perturbed_propagator_settings)

    # Create interpolator for benchmark results
    interpolator_settings = interpolators.lagrange_interpolation(lagrange_interp_order)
    benchmark_interpolator = interpolators.create_one_dimensional_vector_interpolator(
        benchmark_dynamics_simulator.state_history, interpolator_settings)

    # Perform integration of dynamics with different tolerances
    for current_tolerance in integration_tolerances:
        # Define integrator step settings
        initial_time_step = 10.0
        minimum_step_size = 1.0E-16
        maximum_step_size = np.inf

        # Retrieve coefficient set
        coefficient_set = propagation_setup.integrator.CoefficientSets.rkf_56

        rel_err_tol_input = current_tolerance * multiplier_rel_err_tol
        abs_err_tol_input = current_tolerance * multiplier_abs_err_tol
        # Create integrator settings (for variable-step size integrator settings)
        # step_size_control_settings = (propagation_setup.integrator.step_size_control_elementwise_scalar_tolerance
        # (relative_error_tolerance=relative_error_tolerance_d, absolute_error_tolerance=absolute_error_tolerance_d, safety_factor=safety_factor_d, minimum_factor_increase=minimum_factor_increase_d, maximum_factor_increase=maximum_factor_increase_d))
        step_size_control_settings = propagation_setup.integrator.step_size_control_elementwise_scalar_tolerance(
            relative_error_tolerance=rel_err_tol_input, absolute_error_tolerance=abs_err_tol_input,
            safety_factor=safety_factor_d, minimum_factor_increase=minimum_factor_increase_d,
            maximum_factor_increase=maximum_factor_increase_d)
        # (for variable-step size integrator settings)
        step_size_validation_settings = propagation_setup.integrator.step_size_validation(minimum_step_size,
                                                                                          maximum_step_size)
        # (for variable-step size integrator settings)
        variable_step_integrator_settings = propagation_setup.integrator.runge_kutta_variable_step(
            initial_time_step, coefficient_set, step_size_control_settings,
            step_size_validation_settings)

        # Create variable step-size integrator settings (for propagator)
        integrator_settings = propagation_setup.integrator.runge_kutta_variable_step(
            initial_time_step, coefficient_set, step_size_control_settings,
            step_size_validation_settings)

        # Create variable step-size propagator settings (for dynamics)
        variable_step_propagator_settings = propagation_setup.propagator.translational(
            [current_central_body],
            perturbed_acceleration_models,
            bodies_to_propagate,
            initial_state,
            current_phase_start_time,
            integrator_settings,
            termination_condition
        )

        # Define output file name
        file_output_identifier = "Q3_tolerance_index_" + str(
            integration_tolerances.index(current_tolerance)) + "_phase_index" + str(current_phase)

        # Propagate dynamics for perturbed and unperturbed case
        perturbed_dynamics_simulator = numerical_simulation.create_dynamics_simulator(bodies,
                                                                                      variable_step_propagator_settings)

        state_history_PORCODIO = perturbed_dynamics_simulator.state_history

        write_propagation_results_and_benchmark_difference_to_file(perturbed_dynamics_simulator, file_output_identifier,
                                                                   benchmark_interpolator)

        benchmark_difference = get_difference_wrt_benchmarks(state_history_PORCODIO, benchmark_interpolator)

        data_dictionary = benchmark_difference
        data = result2array(data_dictionary)
        time = data[:, 0]
        lower_time_limit = time[0] + 3 * ref_dt
        upper_time_limit = time[-1] - 3 * ref_dt
        cleaned_data = data[(data[:, 0] > lower_time_limit) &
                            (data[:, 0] < upper_time_limit)]
        cleaned_time = cleaned_data[:, 0]
        err_pos = np.linalg.norm(cleaned_data[:, 1:4], axis=1)
        cleaned_time_relative = (cleaned_time - cleaned_time[0]) / 3600

        ax_diff.plot(cleaned_time_relative, err_pos, label=f'{current_tolerance}', linestyle='--')

    ax_diff.legend(title="Tolerance")
    ax_diff.set_xlabel('Time [hr]')
    ax_diff.set_ylabel(r'$\|\epsilon_r(t)\|$ [m]')
    ax_diff.grid(True)
    ax_diff.set_yscale('log')

plt.show()


def dat_to_array(name):
    with open(name, 'r') as file:
        data_array = file.readlines()

    n = len(data_array)
    m = len(data_array[0].split())
    array = np.zeros((n, m))
    for ii in range(n):
        array[ii, :] = data_array[ii].split()

    return array


# Setup for plots
fig_diff, axes_diff = plt.subplots(nrows=1, ncols=2, figsize=(12, 7))
# fig_diff.suptitle(r'$\Delta t (t)$')

# Flyby Callisto

axes_diff[0].set_title('Callisto fly-by (full arc)')

for i in range(len(integration_tolerances)):
    file_output_identifier = ("SimulationOutput/Q3_tolerance_index_"
                              + str(i) +
                              '_phase_index0_numerical_states.dat')
    data = dat_to_array(file_output_identifier)
    time = data[:, 0]
    time_relative = (time - time[0]) / 3600
    dt = np.diff(time)

    axes_diff[0].plot(time_relative[1:], dt, label=f'{integration_tolerances[i]}', linestyle='--')
axes_diff[0].legend(title="Tolerance")
axes_diff[0].set_xlabel('Time [hr]')
axes_diff[0].set_ylabel(r'$\Delta t$ [s]')
axes_diff[0].grid(True)
axes_diff[0].set_yscale('log')

# GCO500 Ganymede
# ax_diff = axes_diff[current_phase]
axes_diff[1].set_title('Ganymede GCO500 (one single full orbit of JUICE)')
# Retrieve JUICE initial state
initial_state = spice.get_body_cartesian_state_at_epoch(
    target_body_name="JUICE",
    observer_body_name='Ganymede',
    reference_frame_name=global_frame_orientation,
    aberration_corrections="NONE",
    ephemeris_time=initial_times_per_phase[1]
)
mu_ganymede = bodies.get_body('Ganymede').gravitational_parameter
keplerian_elements_gany = (tudatpy.kernel.astro.element_conversion.
                           cartesian_to_keplerian(initial_state, mu_ganymede))
T_orbit_ganymede = 2 * np.pi * np.sqrt(keplerian_elements_gany[0] ** 3 / mu_ganymede)

for i in range(len(integration_tolerances)):
    file_output_identifier = ("SimulationOutput/Q3_tolerance_index_"
                              + str(i) +
                              '_phase_index1_numerical_states.dat')
    data = dat_to_array(file_output_identifier)
    shift = 3600 * 4
    t_min = data[0, 0] + shift
    t_max = data[0, 0] + shift + T_orbit_ganymede
    time = (data[(data[:, 0] >= t_min) & (data[:, 0] <= t_max)])[:, 0]
    time_relative = (time - data[0, 0]) / 3600
    dt = np.diff(time)

    axes_diff[1].plot(time_relative[1:], dt, label=f'{integration_tolerances[i]}', linestyle='--')

axes_diff[1].legend(title="Tolerance")
axes_diff[1].set_xlabel('Time [hr]')
axes_diff[1].set_ylabel(r'$\Delta t$ [s]')
axes_diff[1].grid(True)
axes_diff[1].set_yscale('log')

plt.show()