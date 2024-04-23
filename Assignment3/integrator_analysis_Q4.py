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
from matplotlib.offsetbox import AnnotationBbox, TextArea

def dat_to_array(name):
    with open(name, 'r') as file:
        data_array = file.readlines()

    n = len(data_array)
    m = len(data_array[0].split())
    array = np.zeros((n, m))
    for ii in range(n):
        array[ii, :] = data_array[ii].split()

    return array

current_directory = os.getcwd()

# Load spice kernels.
spice.load_standard_kernels()
spice.load_kernel(current_directory + "/juice_mat_crema_5_1_150lb_v01.bsp")

# Create the bodies for the numerical simulation
bodies = create_bodies()
bodies_to_propagate = ['JUICE']

# Define list of integrator tolerances
integration_tolerances = [1.0E-14, 1.0E-12, 1.0E-10, 1.0E-8, 1.0E-6] # use tolerances of 10−14, 10−12, ..., 10−6
# INPUTS
step_sizes = [16, 32, 64, 128, 256, 512] # Generate numerical solutions with Δt = 16, 32, 64, ..., 512 seconds
dt_flyby = 64.0 # CALLISTO
dt_GCO500 = 64.0 # GANYMEDE
lagrange_interp_order = 8
ref_dt_list = [dt_flyby, dt_GCO500]

# overview of the different integrator performances, and assess -for each phasewhich option would be the most suitable from a performance point of view. For this question, use six different integrators:
# • Variable step RKF4(5)
# • Variable step RKF5(6)
# • Variable step RKF7(8)
# • Fixed step RKF7(8) with order to use=higher (so effectively an RK8)
# • Fixed step RKF5(6) with order to use=higher (so effectively an RK6)
# • Fixed step RKF 4(5) with order to use=lower (so effectively an RK4)

# Iterate over the mission phases
for current_phase in range(len(central_bodies_per_phase)):

    # Create initial state and time
    current_phase_start_time = initial_times_per_phase[current_phase]
    current_phase_end_time = (current_phase_start_time +
                              propagation_times_per_phase[current_phase])
    # Define central body of propagation
    current_central_body = central_bodies_per_phase[current_phase]
    # Retrieve JUICE initial state
    initial_state = spice.get_body_cartesian_state_at_epoch(
        target_body_name="JUICE",
        observer_body_name=current_central_body,
        reference_frame_name=global_frame_orientation,
        aberration_corrections="NONE",
        ephemeris_time=current_phase_start_time
    )
    # Create acceleration models for perturbed case
    perturbed_acceleration_models = get_perturbed_accelerations(
        current_central_body, bodies)
    # Define termination conditions (enforce exact termination time)
    termination_condition = propagation_setup.propagator.time_termination(
        current_phase_end_time,
        terminate_exactly_on_final_condition=True)

    ##############################################
    ### PART A ###################################
    ##############################################

    # Reference settings benchmark from question 2 to compute the errors

    integrator_settings_ref = get_fixed_step_size_integrator_settings(
        current_phase_start_time, ref_dt_list[current_phase])
    # Create propagator settings for perturbed case
    propagator_settings_ref = (
        propagation_setup.propagator.translational(
            [current_central_body],
            perturbed_acceleration_models,
            bodies_to_propagate,
            initial_state,
            current_phase_start_time,
            integrator_settings_ref,
            termination_condition
        ))
    # Propagate dynamics
    dynamics_simulator_ref = (
        numerical_simulation.create_dynamics_simulator(
            bodies, propagator_settings_ref))
    # Create interpolator for reference results
    interpolator_settings = interpolators.lagrange_interpolation(
        lagrange_interp_order)

    interpolator_ref = (
        interpolators.create_one_dimensional_vector_interpolator(
            dynamics_simulator_ref.state_history,
            interpolator_settings))

    # Array to save number of function evaluation for each step size for each integrator
    number_function_evaluations = np.zeros((6, len(step_sizes)))

    # Fixed Steps integrators # with the previous step sizes 16, 32... 512
    for i in range(len(step_sizes)):
        time_step = step_sizes[i]

        # Fixed step RKF 4(5) with order to use=lower (so effectively an RK4)
        coefficient_set_4 = propagation_setup.integrator.rkf_45
        integrator_settings_4 = (
            propagation_setup.integrator.runge_kutta_fixed_step_size(
                time_step, coefficient_set_4,
                order_to_use=propagation_setup.
                integrator.OrderToIntegrate.lower))
        rk4_propagator_settings = (
            propagation_setup.propagator.translational(
                [current_central_body],
                perturbed_acceleration_models,
                bodies_to_propagate,
                initial_state,
                current_phase_start_time,
                integrator_settings_4,
                termination_condition
            ))
        # Define output file name
        file_output_identifier = ("Q4_step_size_index_" + str(i) +
                                  "_phase_index" + str(current_phase) +
                                  '_rk4')
        # Propagate dynamics for perturbed and unperturbed case
        rk4_dynamics_simulator = (
            numerical_simulation.create_dynamics_simulator(
                bodies, rk4_propagator_settings))

        write_propagation_results_and_benchmark_difference_to_file(
            rk4_dynamics_simulator,
            file_output_identifier,
            interpolator_ref)

        # Save function eval
        number_functions_evaluations_dict = (rk4_dynamics_simulator.
                                             cumulative_number_of_function_evaluations)
        number_function_evaluations[0, i] = list(number_functions_evaluations_dict.values())[-1]

        # Fixed step RKF5(6) with order to use=higher (so effectively an RK6)
        coefficient_set_6 = propagation_setup.integrator.rkf_56
        integrator_settings_6 = (
            propagation_setup.integrator.runge_kutta_fixed_step_size(
                time_step, coefficient_set_6,
                order_to_use=propagation_setup.
                integrator.OrderToIntegrate.higher))
        rk6_propagator_settings = (
            propagation_setup.propagator.translational(
                [current_central_body],
                perturbed_acceleration_models,
                bodies_to_propagate,
                initial_state,
                current_phase_start_time,
                integrator_settings_6,
                termination_condition
            ))
        # Define output file name
        file_output_identifier = ("Q4_step_size_index_" + str(i) +
                                  "_phase_index" + str(current_phase) +
                                  '_rk6')
        # Propagate dynamics for perturbed and unperturbed case
        rk6_dynamics_simulator = (
            numerical_simulation.create_dynamics_simulator(
                bodies, rk6_propagator_settings))

        write_propagation_results_and_benchmark_difference_to_file(
            rk6_dynamics_simulator,
            file_output_identifier,
            interpolator_ref)
        # Save function eval
        number_functions_evaluations_dict = (rk6_dynamics_simulator.
                                             cumulative_number_of_function_evaluations)
        number_function_evaluations[1, i] = list(number_functions_evaluations_dict.values())[-1]

        # Fixed step RKF7(8) with order to use=higher (so effectively an RK8)
        coefficient_set_8 = propagation_setup.integrator.rkf_78
        integrator_settings_8 = (
            propagation_setup.integrator.runge_kutta_fixed_step_size(
                time_step, coefficient_set_8,
                order_to_use=propagation_setup.
                integrator.OrderToIntegrate.higher))
        rk8_propagator_settings = (
            propagation_setup.propagator.translational(
                [current_central_body],
                perturbed_acceleration_models,
                bodies_to_propagate,
                initial_state,
                current_phase_start_time,
                integrator_settings_8,
                termination_condition
            ))
        # Define output file name
        file_output_identifier = ("Q4_step_size_index_" + str(i) +
                                  "_phase_index" + str(current_phase) +
                                  '_rk8')
        # Propagate dynamics for perturbed and unperturbed case
        rk8_dynamics_simulator = (
            numerical_simulation.create_dynamics_simulator(
                bodies, rk8_propagator_settings))

        write_propagation_results_and_benchmark_difference_to_file(
            rk8_dynamics_simulator,
            file_output_identifier,
            interpolator_ref)

        # Save function eval
        number_functions_evaluations_dict = (rk8_dynamics_simulator.
                                             cumulative_number_of_function_evaluations)
        number_function_evaluations[2, i] = list(number_functions_evaluations_dict.values())[-1]

    # Variable Steps integrators (For the variable-step integrator, use tolerances of 10−14, 10−12, ..., 10−6)
    for i in range(len(integration_tolerances)):
        current_tolerance = integration_tolerances[i]

        # Define integrator step settings
        initial_time_step = 10.0
        minimum_step_size = 1.0E-16
        maximum_step_size = np.inf

        # Variable step RKF4(5)
        # Retrieve coefficient set
        coefficient_set_45 = (
            propagation_setup.integrator.CoefficientSets.rkf_45)
        # Create variable step-size integrator settings
        step_size_control_settings_45 = (
            propagation_setup.integrator.
            step_size_control_elementwise_scalar_tolerance(current_tolerance, current_tolerance))
        step_size_validation_settings_45 = (
            propagation_setup.integrator.step_size_validation(
                minimum_step_size, maximum_step_size))
        rkf45_integrator_settings = (
            propagation_setup.integrator.runge_kutta_variable_step(
                initial_time_step, coefficient_set_45,
                step_size_control_settings_45,
                step_size_validation_settings_45))
        rkf45_propagator_settings = (
            propagation_setup.propagator.translational(
                [current_central_body],
                perturbed_acceleration_models,
                bodies_to_propagate,
                initial_state,
                current_phase_start_time,
                rkf45_integrator_settings,
                termination_condition
            ))
        # Define output file name
        file_output_identifier = ("Q4_tolerance_index_" + str(i) +
                                  "_phase_index" + str(current_phase) +
                                  '_rkf45')

        # Propagate dynamics for perturbed and unperturbed case
        rkf45_dynamics_simulator = (
            numerical_simulation.create_dynamics_simulator(
                bodies, rkf45_propagator_settings))

        write_propagation_results_and_benchmark_difference_to_file(
            rkf45_dynamics_simulator,
            file_output_identifier,
            interpolator_ref)

        # Save function eval
        number_functions_evaluations_dict = (rkf45_dynamics_simulator.
                                             cumulative_number_of_function_evaluations)
        number_function_evaluations[3, i] = list(number_functions_evaluations_dict.values())[-1]

        # Variable step RKF5(6)
        # Retrieve coefficient set
        coefficient_set_56 = (
            propagation_setup.integrator.CoefficientSets.rkf_56)
        # Create variable step-size integrator settings
        step_size_control_settings_56 = (
            propagation_setup.integrator.
            step_size_control_elementwise_scalar_tolerance(current_tolerance, current_tolerance))
        step_size_validation_settings_56 = (
            propagation_setup.integrator.step_size_validation(
                minimum_step_size, maximum_step_size))
        rkf56_integrator_settings = (
            propagation_setup.integrator.runge_kutta_variable_step(
                initial_time_step, coefficient_set_56,
                step_size_control_settings_56,
                step_size_validation_settings_56))
        rkf56_propagator_settings = (
            propagation_setup.propagator.translational(
                [current_central_body],
                perturbed_acceleration_models,
                bodies_to_propagate,
                initial_state,
                current_phase_start_time,
                rkf56_integrator_settings,
                termination_condition
            ))
        # Define output file name
        file_output_identifier = ("Q4_tolerance_index_" + str(i) +
                                  "_phase_index" + str(current_phase) +
                                  '_rkf56')

        # Propagate dynamics for perturbed and unperturbed case
        rkf56_dynamics_simulator = (
            numerical_simulation.create_dynamics_simulator(
                bodies, rkf56_propagator_settings))

        write_propagation_results_and_benchmark_difference_to_file(
            rkf56_dynamics_simulator,
            file_output_identifier,
            interpolator_ref)
        # Save function eval
        number_functions_evaluations_dict = (rkf56_dynamics_simulator.
                                             cumulative_number_of_function_evaluations)
        number_function_evaluations[4, i] = list(number_functions_evaluations_dict.values())[-1]

        # Variable step RKF7(8)
        # Retrieve coefficient set
        coefficient_set_78 = (
            propagation_setup.integrator.CoefficientSets.rkf_78)
        # Create variable step-size integrator settings
        step_size_control_settings_78 = (
            propagation_setup.integrator.
            step_size_control_elementwise_scalar_tolerance(current_tolerance, current_tolerance))
        step_size_validation_settings_78 = (
            propagation_setup.integrator.step_size_validation(
                minimum_step_size, maximum_step_size))
        rkf78_integrator_settings = (
            propagation_setup.integrator.runge_kutta_variable_step(
                initial_time_step, coefficient_set_78,
                step_size_control_settings_78,
                step_size_validation_settings_78))
        rkf78_propagator_settings = (
            propagation_setup.propagator.translational(
                [current_central_body],
                perturbed_acceleration_models,
                bodies_to_propagate,
                initial_state,
                current_phase_start_time,
                rkf78_integrator_settings,
                termination_condition
            ))
        # Define output file name
        file_output_identifier = ("Q4_tolerance_index_" + str(i) +
                                  "_phase_index" + str(current_phase) +
                                  '_rkf78')

        # Propagate dynamics for perturbed and unperturbed case
        rkf78_dynamics_simulator = (
            numerical_simulation.create_dynamics_simulator(
                bodies, rkf78_propagator_settings))

        write_propagation_results_and_benchmark_difference_to_file(
            rkf78_dynamics_simulator,
            file_output_identifier,
            interpolator_ref)

        # Save function eval
        number_functions_evaluations_dict = (rkf78_dynamics_simulator.
                                             cumulative_number_of_function_evaluations)
        number_function_evaluations[5, i] = list(number_functions_evaluations_dict.values())[-1]
    np.savetxt('SimulationOutput/Q4_fun_eval_phase_index' +
               str(current_phase) + '.dat', number_function_evaluations)

##############################################
### PART A ###################################
##############################################
fig_diff, axes_diff = plt.subplots(nrows=1, ncols=2, figsize=(12, 7))
fig_diff.suptitle(r'Maximum integration error in the position vs. number of function evaluations')

for current_phase in range(len(central_bodies_per_phase)):
    ref_dt = ref_dt_list[current_phase]
    fun_eval_number = np.loadtxt('SimulationOutput/Q4_fun_eval_phase_index' +
                                 str(current_phase) + '.dat')
    max_error = np.zeros((6, len(step_sizes)))

    # Define central body of propagation
    current_central_body = central_bodies_per_phase[current_phase]

    # for plotting
    ax_diff = axes_diff[current_phase]
    ax_diff.set_title(current_central_body)

    # Add horizontal line at y = 10^0 (which is 1) (position accuracy requirement of 1 meters)
    ax_diff.axhline(y=1, color='r', linestyle='--')

    # Fixed step size loop
    rk_order_fixed = [4, 6, 8]
    for i in range(len(rk_order_fixed)):
        for ii in range(len(step_sizes)):
            # Define output file name
            file_output_identifier = ('SimulationOutput/Q4_step_size_index_'
                                      + str(ii) + "_phase_index" +
                                      str(current_phase) +
                                      '_rk' + str(rk_order_fixed[i]) +
                                      '_benchmark_difference.dat')
            data = dat_to_array(file_output_identifier)
            time = data[:, 0]
            lower_time_limit = time[0] + 3 * ref_dt
            upper_time_limit = time[-1] - 3 * ref_dt
            data_accepted = data[(data[:, 0] > lower_time_limit) &
                                 (data[:, 0] < upper_time_limit)]
            time_accepted = data_accepted[:, 0]
            error = np.linalg.norm(data_accepted[:, 1:4], axis=1)
            max_error[i, ii] = np.max(error)

        ax_diff.plot(fun_eval_number[i], max_error[i], label=f'Fixed S. RK{rk_order_fixed[i]}', linestyle='dotted',
                     marker='x')

    # Variable step size loop
    rkf_order_variable = [45, 56, 78]
    for i in range(len(rkf_order_variable)):
        for ii in range(
                len(integration_tolerances)):  # integration_tolerances = [1.0E-14, 1.0E-12, 1.0E-10, 1.0E-8, 1.0E-6]

            # Define output file name
            file_output_identifier = ('SimulationOutput/Q4_tolerance_index_'
                                      + str(ii) + "_phase_index" +
                                      str(current_phase) +
                                      '_rkf' + str(rkf_order_variable[i]) +
                                      '_benchmark_difference.dat')
            data = dat_to_array(file_output_identifier)
            time = data[:, 0]
            lower_time_limit = time[0] + 3 * ref_dt
            upper_time_limit = time[-1] - 3 * ref_dt
            data_accepted = data[(data[:, 0] > lower_time_limit) &
                                 (data[:, 0] < upper_time_limit)]
            time_accepted = data_accepted[:, 0]
            error = np.linalg.norm(data_accepted[:, 1:4], axis=1)
            max_error[i + 3, ii] = np.max(error)

        max_error[i + 3, -1] = np.nan
        fun_eval_number[i + 3, -1] = np.nan
        ax_diff.plot(fun_eval_number[i + 3], max_error[i + 3], label=f'Variable S. RKF{rkf_order_variable[i]}',
                     linestyle='--', marker='o')

    ax_diff.legend(title="Integrator")
    ax_diff.set_xlabel('Function evaluation number')
    ax_diff.set_ylabel(r'Maximum Error [m]')
    ax_diff.grid(True)
    ax_diff.set_yscale('log')
    ax_diff.set_xscale('log')

plt.show()

##############################################
### PART Ci ##################################
##############################################

# Integrator choice for orbit phase: Fixed Step RFK7(8) - RK(8)
# Integrator choice for flyby phase: Variable Step RFK78
# Create figure and axes for subplots
fig_diff, axes_diff = plt.subplots(nrows=1, ncols=2, figsize=(12, 7))
fig_diff.suptitle(
    'Maximum integration error in the position vs. number of function evaluations for the chosen integrators')

plot_ganym_funcnumb = []
plot_ganym_maxerr = []
plot_calli_funcnumb = []
plot_calli_maxerr = []
for current_phase in range(len(central_bodies_per_phase)):
    ref_dt = ref_dt_list[current_phase]
    fun_eval_number = np.loadtxt(f'SimulationOutput/Q4_fun_eval_phase_index{current_phase}.dat')
    max_error = np.zeros((6, len(step_sizes)))

    # Define central body of propagation
    current_central_body = central_bodies_per_phase[current_phase]

    # Select the appropriate axis for plotting
    ax_diff = axes_diff[current_phase]
    ax_diff.set_title(current_central_body)

    ax_diff.axhline(y=1, color='r', linestyle='--')

    if current_central_body == 'Callisto':  # Callisto flyby with variable RKF78
        order_variable = 56  # Specific order variable [45, 56, 78]
        specific_list = integration_tolerances
    elif current_central_body == 'Ganymede':  # Ganymede GCO500 with fixed RKF78 (RK8)
        order_fixed = 8  # Specific order for fixed [4,6,8]
        specific_list = step_sizes

    # Fixed step size - only plot RKF8 on Ganymede plot
    if current_central_body == 'Ganymede':  # Specific order for fixed [4,6,8] ([45, 56, 78] is later)
        for ii, step_size in enumerate(step_sizes):  # step_sizes = [16, 32, 64, 128, 256, 512]
            # for ii, step_or_tol in enumerate(specific_list):
            file_output_identifier = (
                f'SimulationOutput/Q4_step_size_index_{ii}_phase_index{current_phase}_rk{order_fixed}_benchmark_difference.dat')
            data = dat_to_array(file_output_identifier)
            time = data[:, 0]
            lower_time_limit = time[0] + 3 * ref_dt
            upper_time_limit = time[-1] - 3 * ref_dt
            data_accepted = data[(data[:, 0] > lower_time_limit) & (data[:, 0] < upper_time_limit)]
            error = np.linalg.norm(data_accepted[:, 1:4], axis=1)
            max_error[2, ii] = np.max(error)  # Index 2 is arbitrary here for storage

        plot_ganym_funcnumb.append(fun_eval_number[2])
        plot_ganym_maxerr.append(max_error[2])
        ax_diff.plot(fun_eval_number[2], max_error[2], label=f'Fixed Step RK{order_fixed}', linestyle='dotted',
                     marker='o')

    # Variable step size - only plot RK78 on Callisto plot
    if current_central_body == 'Callisto':  # [45, 56, 78]
        for ii in range(
                len(integration_tolerances)):  # integration_tolerances = [1.0E-14, 1.0E-12, 1.0E-10, 1.0E-8, 1.0E-6]
            file_output_identifier = (
                f'SimulationOutput/Q4_tolerance_index_{ii}_phase_index{current_phase}_rkf{order_variable}_benchmark_difference.dat')
            data = dat_to_array(file_output_identifier)
            time = data[:, 0]
            lower_time_limit = time[0] + 3 * ref_dt
            upper_time_limit = time[-1] - 3 * ref_dt
            data_accepted = data[(data[:, 0] > lower_time_limit) & (data[:, 0] < upper_time_limit)]
            error = np.linalg.norm(data_accepted[:, 1:4], axis=1)
            max_error[4, ii] = np.max(error)  # Index 5 is arbitrary here for storage
        plot_calli_funcnumb.append(fun_eval_number[4])
        plot_calli_maxerr.append(max_error[4])
        ax_diff.plot(fun_eval_number[4], max_error[4], label=f'Variable Step RKF{order_variable}', linestyle='--',
                     marker='o')

    ax_diff.legend(title="Integrator Type")
    ax_diff.set_xlabel('Number of Function Evaluations')
    ax_diff.set_ylabel('Maximum Error [m]')
    ax_diff.grid(True)
    ax_diff.set_yscale('log')
    ax_diff.set_xscale('log')

plt.show()


##############################################
### PART CiV2 ################################
##############################################

from matplotlib.lines import Line2D

list_of_ganym_func = plot_ganym_funcnumb[0].tolist()
list_of_ganym_maxerr = plot_ganym_maxerr[0].tolist()
list_of_calli_func = plot_calli_funcnumb[0].tolist()
list_of_calli_maxerr = plot_calli_maxerr[0].tolist()
# Labels for the data points
calli_labels = integration_tolerances  # integration_tolerances = [1.0E-14, 1.0E-12, 1.0E-10, 1.0E-8, 1.0E-6]
ganym_labels = step_sizes  # List of size 6  # step_sizes = [16, 32, 64, 128, 256, 512]

# Different markers for each data point:
calli_markers = ['o', 's', '^', 'D', 'p']
ganym_markers = ['o', 's', '^', 'D', 'p', '*']

# Create subplots
fig_chosenint, axs = plt.subplots(nrows=1, ncols=2, figsize=(12, 7))
fig_chosenint.suptitle(
    'Maximum integration error in the position vs. number of function evaluations for the chosen integrators')
# Add title both subplots
axs[0].set_title('Callisto flyby')
axs[1].set_title('Ganymede GCO500')

# axs[0].legend(title="Tolerances")
# axs[1].legend(title="Step Size")
# Plot Calli data with a line and markers
axs[0].plot(list_of_calli_func, list_of_calli_maxerr, '-k')  # Label for line
for x, y, label, marker in zip(list_of_calli_func, list_of_calli_maxerr, calli_labels, calli_markers):
    axs[0].plot(x, y, marker=marker, linestyle='-', label=label)  # Label for each marker

# Plot Ganym data with a line and markers
axs[1].plot(list_of_ganym_func, list_of_ganym_maxerr, '-k')  # Label for line
for x, y, label, marker in zip(list_of_ganym_func, list_of_ganym_maxerr, ganym_labels, ganym_markers):
    axs[1].plot(x, y, marker=marker, linestyle='-', label=label)  # Label for each marker

# Set properties for each subplot
for ax in (axs[0], axs[1]):
    ax.set_xlabel('Number of Function Evaluations')
    ax.set_ylabel('Maximum Error [m]')
    ax.grid(True)
    ax.set_yscale('log')
    ax.set_xscale('log')
    ax.axhline(y=1, color='r', linestyle='--')
    # Custom legends for each plot
    if ax == axs[0]:
        legend_line = ax.legend(handles=[Line2D([0], [0], color='black', label='Variable Step RKF5(6)')],
                                loc='lower left')
        legend_markers = ax.legend(title="Tolerances [-]", loc='upper right')
    else:
        legend_line = ax.legend(handles=[Line2D([0], [0], color='black', label='Fixed Step RK8')], loc='lower left')
        legend_markers = ax.legend(title="Step Sizes [s]", loc='upper right')

    # Add the line legend back after adding the markers legend
    ax.add_artist(legend_line)
plt.show()

##############################################
### PART Cii #################################
##############################################

# Integrator choice for orbit phase: Fixed Step RKF7(8)-RK8 (or Variable Step RKF78?)
# Integrator choice for flyby phase: Variable Step RKF78\\
# Create figure and axes for subplots
fig_diff, axes_diff = plt.subplots(nrows=1, ncols=2, figsize=(12, 7))
fig_diff.suptitle('Integration error in the position vs. time for the chosen integrators')

for current_phase in range(len(central_bodies_per_phase)):
    ref_dt = ref_dt_list[current_phase]
    fun_eval_number = np.loadtxt(f'SimulationOutput/Q4_fun_eval_phase_index{current_phase}.dat')
    max_error = np.zeros((6, len(step_sizes)))

    # Define central body of propagation
    current_central_body = central_bodies_per_phase[current_phase]

    # Select the appropriate axis for plotting
    ax_diff = axes_diff[current_phase]
    ax_diff.set_title(current_central_body)

    ax_diff.axhline(y=1, color='r', linestyle='--')

    if current_central_body == 'Callisto':  # Callisto flyby with variable RKF78
        order_variable = 56  # Specific order variable [45, 56, 78]
    elif current_central_body == 'Ganymede':  # Ganymede GCO500 with fixed RKF78 (RK8)
        order_fixed = 8  # Specific order for fixed [4,6,8]

    # Fixed step size - only plot RKF8 on Ganymede plot
    if current_central_body == 'Ganymede':
        # for ii in range(len(step_sizes)): # step_sizes = [16, 32, 64, 128, 256, 512]
        ii = 4
        file_output_identifier = (f'SimulationOutput/Q4_step_size_index_{ii}_phase_index{current_phase}_rk{order_fixed}_benchmark_difference.dat')
        data = dat_to_array(file_output_identifier)
        time = data[:, 0]
        lower_time_limit = time[0] + 3 * ref_dt
        upper_time_limit = time[-1] - 3 * ref_dt
        data_accepted = data[(data[:, 0] > lower_time_limit) & (data[:, 0] < upper_time_limit)]
        error = np.linalg.norm(data_accepted[:, 1:4], axis=1)
        # max_error[2, ii] = np.max(error)  # Index 2 is arbitrary here for storage
        ax_diff.plot((data_accepted[:,0] - data_accepted[0,0])/3600, error, label=f'Fixed Step RK{order_fixed}, Step Size={step_sizes[ii]}s', linestyle='dotted', marker='x', markersize=3)

    # Variable step size - only plot RK56 on Callisto plot
    if current_central_body == 'Callisto': # [45, 56, 78]
        # for ii in range(len(integration_tolerances)): # integration_tolerances = [1.0E-14, 1.0E-12, 1.0E-10, 1.0E-8, 1.0E-6]
        ii = 2
        file_output_identifier = (f'SimulationOutput/Q4_tolerance_index_{ii}_phase_index{current_phase}_rkf{order_variable}_benchmark_difference.dat')
        data = dat_to_array(file_output_identifier)
        time = data[:, 0]
        lower_time_limit = time[0] + 3 * ref_dt
        upper_time_limit = time[-1] - 3 * ref_dt
        data_accepted = data[(data[:, 0] > lower_time_limit) & (data[:, 0] < upper_time_limit)]
        error = np.linalg.norm(data_accepted[:, 1:4], axis=1)
        # max_error[5, ii] = np.max(error)  # Index 5 is arbitrary here for storage
        ax_diff.plot((data_accepted[:,0] - data_accepted[0,0])/3600, error, label=f'Variable Step RKF{order_variable}, Tolerance={integration_tolerances[ii]}', linestyle='--', marker='o')

    ax_diff.legend(title="Integrator Type")
    ax_diff.set_xlabel('Time [hr]')
    ax_diff.set_ylabel('Error [m]')
    ax_diff.grid(True)
    ax_diff.set_yscale('log')
    # ax_diff.set_xscale('log')

plt.show()
