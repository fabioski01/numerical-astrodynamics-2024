'''
Copyright (c) 2010-2020, Delft University of Technology
All rights reserved

This file is part of the Tudat. Redistribution and use in source and
binary forms, with or without modification, are permitted exclusively
under the terms of the Modified BSD license. You should have received
a copy of the license with this file. If not, please or visit:
http://tudat.tudelft.nl/LICENSE.
'''

# Integration error with perturbations, estimated from step halving and from a benchmark.

from integrator_analysis_helper_functions import *
import matplotlib.pyplot as plt
import numpy as np

# Load spice kernels.
spice.load_standard_kernels()
spice.load_kernel("../data/juice_mat_crema_5_1_150lb_v01.bsp")

# Create the bodies for the numerical simulation
bodies = create_bodies( )

# Define list of step size for integrator to take
step_sizes = [16, 32, 64, 128, 256, 512] # Generate numerical solutions with Δt = 16, 32, 64, ..., 512 seconds

##############################################
### PART A ###################################
##############################################

# Setup for norm of differences plots
fig_diff, axes_diff = plt.subplots(nrows=1, ncols=2, figsize=(12, 7))
fig_diff.suptitle(r'$\epsilon_r(t;\Delta t) \approx r(t;\Delta t) - r(t;\Delta t/2)$')
# Iterate over phases
for current_phase in range(len(central_bodies_per_phase)):

    # Create initial state and time
    current_phase_start_time = initial_times_per_phase[current_phase]
    current_phase_end_time = current_phase_start_time + propagation_times_per_phase[current_phase]

    # Define current central body
    current_central_body = central_bodies_per_phase[current_phase]

    # Retrieve JUICE initial state
    initial_state = spice.get_body_cartesian_state_at_epoch(
        target_body_name="JUICE",
        observer_body_name=current_central_body,
        reference_frame_name=global_frame_orientation,
        aberration_corrections="NONE",
        ephemeris_time=current_phase_start_time
    )

    # Retrieve acceleration settings without perturbations
    acceleration_models = get_perturbed_accelerations(current_central_body, bodies)

    # Save propagation results for each time step into a list, for analysis after all propagations are done
    propagation_results_per_step_size = list()

    # for plotting
    ax_diff = axes_diff[current_phase]
    ax_diff.set_title(current_central_body)
    # Previous values placeholder for the first three elements
    previous_state = None

    # Iterate over step size
    for step_size in step_sizes:

        # Define integrator settings
        integrator_settings = get_fixed_step_size_integrator_settings(current_phase_start_time, step_size)

        # Define propagator settings
        termination_settings = propagation_setup.propagator.time_termination(current_phase_end_time)
        bodies_to_propagate = ['JUICE']
        propagator_settings = propagation_setup.propagator.translational(
            [str(current_central_body)],
            acceleration_models,
            bodies_to_propagate,
            initial_state,
            current_phase_start_time,
            integrator_settings,
            termination_settings,
        )

        # Propagate dynamics
        dynamics_simulator = numerical_simulation.create_dynamics_simulator(
            bodies, propagator_settings)
        state_history = dynamics_simulator.state_history
        propagation_results_per_step_size.append(state_history)

        # Write results to files
        file_output_identifier = "Q2_step_size_" + str(step_size) + "_phase_index" + str(current_phase)
        write_propagation_results_and_analytical_difference_to_file(
            dynamics_simulator, file_output_identifier, bodies.get_body(current_central_body).gravitational_parameter)

        if previous_state is not None:
            # Extract all values into a list of arrays
            values_list_curr = list(state_history.values())
            values_list_prev = list(previous_state.values())

            # Combine arrays into a single numpy array
            curr_values = np.stack(values_list_curr, axis=0)
            prev_values = np.stack(values_list_prev, axis=0)

            # Slice to take every second element from prev_values
            sliced_prev_values = prev_values[::2, :]

            time = list(state_history.keys())
            time_hours = [t / 3600.0 - current_phase_start_time / 3600.0 for t in time]

            # Check and adjust shapes to match the smaller one
            if sliced_prev_values.shape[0] < curr_values.shape[0]:
                # If sliced previous values array is smaller, truncate current values array
                curr_values = curr_values[:sliced_prev_values.shape[0], :]
                time_hours = time_hours[:len(sliced_prev_values)]
            elif sliced_prev_values.shape[0] > curr_values.shape[0]:
                # If sliced previous values array is larger, truncate it
                sliced_prev_values = sliced_prev_values[:curr_values.shape[0], :]

            # Now calculate differences
            difference_x = curr_values[:, 0] - sliced_prev_values[:, 0]
            difference_y = curr_values[:, 1] - sliced_prev_values[:, 1]
            difference_z = curr_values[:, 2] - sliced_prev_values[:, 2]

            difference_norm = np.linalg.norm(np.stack((difference_x, difference_y, difference_z)), axis=0)

            ax_diff.plot(time_hours, difference_norm, label=f'{step_size}', linestyle='--')

        # Update previous_state at the end of the current iteration
        previous_state = state_history.copy()  # Use copy to avoid reference issues

    ax_diff.legend(title="Step Sizes [s]")
    ax_diff.set_xlabel('Time [hr]')
    ax_diff.set_ylabel(r'$\|\|\epsilon_r(t; \Delta t)\|\|$ [m]')
    ax_diff.grid(True)
    ax_diff.set_yscale('log')

plt.savefig('Figures/2_step_halving.png', dpi=130, bbox_inches='tight')
plt.show()

##############################################
### PART B ###################################
##############################################
# Setup for norm of differences plots
fig_diff, axes_diff = plt.subplots(nrows=1, ncols=2, figsize=(12, 7))
fig_diff.suptitle(r'$\epsilon_r(t;\Delta t) \approx r(t;\Delta t) - \bar r(t)$')

# INPUTS
dt_flyby = 64.0
dt_GCO500 = 64.0
lagrange_interp_order = 8

ref_dt_list = [dt_flyby, dt_GCO500]
# Iterate over phases
for current_phase in range(len(central_bodies_per_phase)):
    ref_dt = ref_dt_list[current_phase]
    # for plotting

    ### GETTING BENCHMARKS DATA
    # Create initial state and time
    current_phase_start_time = initial_times_per_phase[current_phase]
    current_phase_end_time = (current_phase_start_time +
                              propagation_times_per_phase[current_phase])

    # Define current central body
    current_central_body = central_bodies_per_phase[current_phase]
    ax_diff = axes_diff[current_phase]
    ax_diff.set_title(f"{current_central_body}; reference time step: {ref_dt} [s]")

    # Retrieve JUICE initial state
    initial_state = spice.get_body_cartesian_state_at_epoch(
        target_body_name="JUICE",
        observer_body_name=current_central_body,
        reference_frame_name=global_frame_orientation,
        aberration_corrections="NONE",
        ephemeris_time=current_phase_start_time
    )

    # Retrieve acceleration settings without perturbations
    acceleration_models = get_perturbed_accelerations(
        current_central_body, bodies)

    # Define integrator settings
    integrator_settings = get_fixed_step_size_integrator_settings(
        current_phase_start_time, ref_dt)

    # Define termination condition
    termination_condition = propagation_setup.propagator.time_termination(
        current_phase_end_time, True)
    # Define propagator settings
    propagator_settings = propagation_setup.propagator.translational(
        [current_central_body],
        acceleration_models,
        bodies_to_propagate,
        initial_state,
        current_phase_start_time,
        integrator_settings,
        termination_condition
    )

    # Propagate dynamics
    dynamics_simulator = numerical_simulation.create_dynamics_simulator(
        bodies, propagator_settings)
    ref_dictionary = dynamics_simulator.state_history
    ### END OF BENCHMARK

    ### GETTING DATA FOR OTHER STEP SIZES
    # Save propagation results for each time step into a list, for analysis after all propagations are done
    propagation_results_per_step_size = {}
    # Iterate over step size
    for step_size in step_sizes:
        # Define integrator settings
        integrator_settings = get_fixed_step_size_integrator_settings(
            current_phase_start_time, step_size)
        # Define termination condition
        termination_condition = propagation_setup.propagator.time_termination(
            current_phase_end_time, True)
        # Define propagator settings
        propagator_settings = propagation_setup.propagator.translational(
            [current_central_body],
            acceleration_models,
            bodies_to_propagate,
            initial_state,
            current_phase_start_time,
            integrator_settings,
            termination_condition
        )
        # Propagate dynamics
        dynamics_simulator = numerical_simulation.create_dynamics_simulator(
            bodies, propagator_settings)
        state_history = dynamics_simulator.state_history
        propagation_results_per_step_size[step_size] = state_history

    ### START OF INTERPOLATION
    phase_data = propagation_results_per_step_size
    # Prepare interpolator
    data_to_interpolate = ref_dictionary
    interp_settings = interpolators.lagrange_interpolation(
        number_of_points=lagrange_interp_order)

    interpolator = interpolators.create_one_dimensional_vector_interpolator(
        ref_dictionary, interp_settings)
    keys_benchmark = list(ref_dictionary)
    keys_b_start = keys_benchmark[0] + 3 * ref_dt
    keys_b_end = keys_benchmark[-1] - 3 * ref_dt

    # Compute error
    for i in range(len(step_sizes)):
        states_dt = phase_data[step_sizes[i]]
        if step_sizes[i] < ref_dt:
            keys = list(states_dt)
            for k in keys:
                if k <= keys_b_start or k >= keys_b_end:
                    states_dt.pop(k)
            time_dt = np.asarray(list(states_dt.keys()))
            time_dt_relative = (time_dt - time_dt[0]) / 3600
            error = np.zeros(len(time_dt))
            for k in range(len(time_dt)):
                diff = states_dt[time_dt[k]] - interpolator.interpolate(time_dt[k])
                error[k] = np.linalg.norm(diff[:3])
        if step_sizes[i] == ref_dt:
            continue
        if step_sizes[i] > ref_dt:
            time_dt = np.asarray(list(states_dt.keys()))
            time_dt_relative = (time_dt - time_dt[0]) / 3600
            error = np.zeros(len(time_dt))
            for k in range(len(time_dt)):
                diff = states_dt[time_dt[k]] - ref_dictionary[time_dt[k]]
                error[k] = np.linalg.norm(diff[:3])

        ax_diff.plot(time_dt_relative, error, label=f'{step_sizes[i]}', linestyle='--')
    ax_diff.legend(title="Step Sizes [s]")
    ax_diff.set_xlabel('Time [hr]')
    ax_diff.set_ylabel(r'$\|\epsilon_r(t; \Delta t)\|$ [m]')
    ax_diff.grid(True)
    ax_diff.set_yscale('log')

plt.savefig('Figures/2_benchmark.png', dpi=130, bbox_inches='tight')
plt.show()
