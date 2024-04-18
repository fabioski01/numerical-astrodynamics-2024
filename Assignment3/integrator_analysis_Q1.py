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

current_directory = os.getcwd( )

# Load spice kernels.
spice.load_standard_kernels( )
spice.load_kernel( current_directory + "/juice_mat_crema_5_1_150lb_v01.bsp" );

# Create the bodies for the numerical simulation
bodies = create_bodies( )

# Define list of step size for integrator to take
step_sizes = [16, 32, 64, 128, 256, 512] # Generate numerical solutions with Δt = 16, 32, 64, ..., 512 seconds

# for plotting
fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(12, 7))
fig.suptitle('Integration error in the position against time for each step size')

max_norms = {body: [] for body in central_bodies_per_phase}  # Dictionary to store max norms
fig_max, axes_max = plt.subplots(nrows=1, ncols=2, figsize=(12, 7))
fig_max.suptitle('Maximum integration error in the position as function of the step size')

# Iterate over phases
for current_phase in range(len(central_bodies_per_phase)):  # first Callisto fly-by, then Ganymede orbit
    # Create initial state and time
    current_phase_start_time = initial_times_per_phase[current_phase]
    current_phase_end_time = current_phase_start_time + propagation_times_per_phase[current_phase]

    # Define current centra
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
    acceleration_models = get_unperturbed_accelerations(current_central_body, bodies)

    # for plotting
    ax = axes[current_phase]
    ax.set_title(central_bodies_per_phase[current_phase])
    ax_max = axes_max[current_phase]
    ax_max.set_title(central_bodies_per_phase[current_phase])
    max_norm_per_step_size = []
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
            # output_variables=dependent_variables_to_save
        )  # swapped system_initial_state, departure_epoch, fixed_step_size, termination_settings

        # Propagate dynamics
        dynamics_simulator = numerical_simulation.create_dynamics_simulator(
            bodies, propagator_settings)

        state_history = dynamics_simulator.state_history

        # Compute difference w.r.t. analytical solution to file
        central_body_gravitational_parameter = bodies.get_body(current_central_body).gravitational_parameter
        keplerian_solution_difference = get_difference_wrt_kepler_orbit(
            state_history, central_body_gravitational_parameter)

        # Write results to files
        file_output_identifier = "Q1_step_size_" + str(step_size) + "_phase_index" + str(current_phase)
        write_propagation_results_and_analytical_difference_to_file(
            dynamics_simulator, file_output_identifier, bodies.get_body(current_central_body).gravitational_parameter)

        # to plot
        time = keplerian_solution_difference.keys()
        time_hours = [t / 3600.0 - current_phase_start_time / 3600.0 for t in time]
        error_norm = [np.linalg.norm(v[:3]) for v in keplerian_solution_difference.values()]

        max_norm = max(error_norm)
        max_norm_per_step_size.append(max_norm)

        ax.plot(time_hours, error_norm, label=f'{step_size}')
        ax.set_yscale('log')
    ax.legend(title="Step Sizes [s]")
    ax.set_xlabel('Time [hr]')
    ax.set_ylabel('Error [m]')
    ax.grid(True, which='both', ls="--")

    max_norms[current_central_body] = max_norm_per_step_size
    # Plotting the maximum norm against step sizes
    ax_max.scatter(step_sizes, max_norm_per_step_size, color='royalblue')
    ax_max.set_xscale('log')
    ax_max.set_yscale('log')
    ax_max.set_xlabel('Step Size [s]')
    ax_max.set_ylabel('Maximum Error [m]')
    ax_max.set_xticks(step_sizes)
    ax_max.get_xaxis().set_major_formatter(plt.FuncFormatter(lambda x, _: f'{int(x)}'))
    ax_max.grid(True, ls="--")  # which="both",

plt.show()