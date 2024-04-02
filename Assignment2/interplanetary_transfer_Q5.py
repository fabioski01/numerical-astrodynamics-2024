'''
Copyright (c) 2010-2020, Delft University of Technology
All rigths reserved

This file is part of the Tudat. Redistribution and use in source and
binary forms, with or without modification, are permitted exclusively
under the terms of the Modified BSD license. You should have received
a copy of the license with this file. If not, please or visit:
http://tudat.tudelft.nl/LICENSE.
'''

from interplanetary_transfer_helper_functions import *
import numpy as np # I added this
from tudatpy.util import result2array
from matplotlib import pyplot as plt

# Load spice kernels.
spice.load_standard_kernels( )

# Define directory where simulation output will be written
output_directory = "./SimulationOutput/"

###########################################################################
# RUN CODE FOR QUESTION 5 #################################################
###########################################################################

# Create body objects
bodies = create_simulation_bodies()

# Create Lambert arc state model
lambert_arc_ephemeris = get_lambert_problem_result(bodies, target_body, departure_epoch, arrival_epoch)

###########################################################################
# GETTING SOI CONDITIONS ##################################################
###########################################################################

# Create propagation settings and propagate dynamics
termination_settings = propagation_setup.propagator.time_termination( arrival_epoch )
dynamics_simulator = propagate_trajectory( departure_epoch, termination_settings, bodies, lambert_arc_ephemeris, use_perturbations = True)
# Extract state history from dynamics simulator
state_history = dynamics_simulator.state_history
# Evaluate the Lambert arc model at each of the epochs in the state_history
lambert_history = get_lambert_arc_history( lambert_arc_ephemeris, state_history)

numerical_cartesian_elements = result2array(state_history)
lambert_cartesian_elements = result2array(lambert_history)

dependent_variables = dynamics_simulator.dependent_variable_history
time = dependent_variables.keys()
time_days = [t / constants.JULIAN_DAY - departure_epoch / constants.JULIAN_DAY for t in time]

###########################################################################
# FOR DEPARTURE FROM SOI OF EARTH #########################################
###########################################################################

mu_gravitation_sun = bodies.get_body('Sun').gravitational_parameter
lambert_arc_cartesian = result2array(lambert_history)

earth_kepler_initial = element_conversion.cartesian_to_keplerian(
    spice.get_body_cartesian_state_at_epoch(
        target_body_name="Earth",
        observer_body_name="Sun",
        reference_frame_name=global_frame_orientation,
        aberration_corrections="NONE",
        ephemeris_time=departure_epoch), mu_gravitation_sun)

a_earth = earth_kepler_initial[0]

earth_radius_soi = (a_earth *
             (bodies.get_body('Earth').mass /
              bodies.get_body('Sun').mass)**0.4)

earth_statecartesian = np.vstack([spice.get_body_cartesian_state_at_epoch(
        target_body_name="Earth",
        observer_body_name="Sun",
        reference_frame_name=global_frame_orientation,
        aberration_corrections="NONE",
        ephemeris_time=t).reshape(1, 6) for t in time])

index_soi_earth = -1
for i in range(len(time)):
    if np.linalg.norm(
            earth_statecartesian[i, 0:3] -
            lambert_arc_cartesian[i, 1:4]) > earth_radius_soi:
        index_soi_earth = i
        break

dependent_variables_in_array = result2array(dependent_variables)
# departure_epoch = dependent_variables_in_array[index_soi_earth, 0]

###########################################################################
# FOR ARRIVAL AT SOI OF VENUS #############################################
###########################################################################

venus_kepler_final = element_conversion.cartesian_to_keplerian(
    spice.get_body_cartesian_state_at_epoch(
        target_body_name=target_body,
        observer_body_name="Sun",
        reference_frame_name=global_frame_orientation,
        aberration_corrections="NONE",
        ephemeris_time=arrival_epoch), mu_gravitation_sun)

a_venus = venus_kepler_final[0]

venus_radius_soi = (a_venus *
             (bodies.get_body('Venus').mass /
              bodies.get_body('Sun').mass)**0.4)

venus_statecartesian = np.vstack([spice.get_body_cartesian_state_at_epoch(
        target_body_name=target_body,
        observer_body_name="Sun",
        reference_frame_name=global_frame_orientation,
        aberration_corrections="NONE",
        ephemeris_time=t).reshape(1, 6) for t in time])

index_soi_venus = -1
distance_at_arrival = np.linalg.norm(
            venus_statecartesian[-1, 0:3] -
            lambert_arc_cartesian[-1, 1:4])
if distance_at_arrival > venus_radius_soi:
    delta_end = 0
else:
    for i in range(len(time)):
        if np.linalg.norm(
                venus_statecartesian[-(i+1), 0:3] -
                lambert_arc_cartesian[-(i+1), 1:4]) > venus_radius_soi:
            index_soi_venus = -(i+1)
            break

# arrival_epoch = dependent_variables_in_array[index_soi_venus, 0]

# Set start and end times of full trajectory
time_start = dependent_variables_in_array[index_soi_earth, 0]
time_end = dependent_variables_in_array[index_soi_venus, 0]

###########################################################################
# ALGORITHM ###############################################################
###########################################################################
# Set arc length
number_of_arcs = 10
arc_length = (time_end - time_start) / number_of_arcs


# Objective function
def object_function(delta_vector, t, transition, state_history_nominal_values, threshold):
    n_items = len(t)
    delta_x_tilda = np.zeros((n_items, 6))
    for j in range(n_items):  # Compute states using transition matrix
        phi = transition[t[j]]
        delta_x_tilda[j, :] = phi @ delta_vector
    term_settings = propagation_setup.propagator.time_termination(
        t[-1], True)  # Compute states using numerical simulation
    dynamics_simulator = propagate_trajectory(
        t[0], term_settings, bodies,
        lambert_arc_ephemeris, use_perturbations=True,
        initial_state_correction=delta_vector)
    state_history = dynamics_simulator.state_history
    state_history_perturbated_values = np.asarray(list(state_history.values()))

    error_vector = delta_x_tilda - state_history_perturbated_values + state_history_nominal_values  # Compute error
    if threshold > 1e3:
        error = np.linalg.norm(error_vector[:, :3], axis=1)
    else:
        error = np.linalg.norm(error_vector[:, 3:6], axis=1)

    E = np.abs(threshold - np.max(error))

    return E


def gradient_function(delta, t, transition, state_history_nominal_values, threshold, small_delta):
    small_delta_magnitude = np.linalg.norm(small_delta)
    if small_delta_magnitude == 0:
        small_delta_magnitude = 1e-9  # Prevent division by zero
    g = (
            (object_function(delta + small_delta, t, transition, state_history_nominal_values, threshold) -
             object_function(delta - small_delta, t, transition, state_history_nominal_values, threshold)) /
            (2 * small_delta_magnitude))

    return g


perturbation_limits = []
for arc_index in range(number_of_arcs):

    # Compute start and end time for current arc
    current_arc_initial_time = time_start + arc_index * arc_length
    current_arc_final_time = time_start + (1 + arc_index) * arc_length

    # Get propagator settings for state_history_perturbated_values forward arc
    termination_settings = propagation_setup.propagator.time_termination(
        current_arc_final_time, True)
    arc_initial_state = lambert_arc_ephemeris.cartesian_state(
        current_arc_initial_time)
    propagator_settings = get_perturbed_propagator_settings(
        bodies, arc_initial_state, current_arc_initial_time,
        termination_settings)

    ###########################################################################
    # PROPAGATE NOMINAL TRAJECTORY AND VARIATIONAL EQUATIONS ##################
    ###########################################################################

    sensitivity_parameters = get_sensitivity_parameter_set(
        propagator_settings, bodies)
    variational_equations_simulator = (
        numerical_simulation.create_variational_equations_solver(
            bodies, propagator_settings, sensitivity_parameters))

    state_transition_result = (
        variational_equations_simulator.state_transition_matrix_history)
    state_history_nominal_values_integration_result = variational_equations_simulator.state_history
    state_state_history_nominal_values = np.asarray(list(state_history_nominal_values_integration_result.values()))
    # Computer arc initial state before applying variations
    time = list(state_transition_result.keys())
    initial_epoch = time[0]
    original_initial_state = state_history_nominal_values_integration_result[initial_epoch]

    ###########################################################################
    # START ANALYSIS ALGORITHM FOR QUESTION 4 #################################
    ###########################################################################

    # This vector will hold the maximum permitted initial state perturbations for which the linearization is valid for the current arc. The vector is initialized to 0, and each of its 6 entries is computed in the 6 iterations of the coming for loop (that runs over the iteration variable 'entry')
    tolerance_position = 1e2
    tolerance_velocity = 1e-3
    delta_derivative = 1e-2
    alpha_pos = 1e4
    alpha_vel = 1e-1

    perturbation_initialguess_array_nuove = np.array([
        [30162383., 26626082., 30323817., 132., 113., 135.
         ],  # Row 1
        [3.461192e+08, 2.675701e+08, 4.171469e+08, 448.233132, 343.859699, 574.726302
         ],  # Row 2
        [4.568696e+08, 3.352464e+08, 5.094352e+08, 489.401621, 347.125719, 518.809814

         ],  # Row 3
        [4.468907e+08, 3.102933e+08, 4.471500e+08, 468.268680, 322.378929, 470.428439

         ],  # Row 4
        [4.274146e+08, 2.982079e+08, 4.009785e+08, 435.028413, 320.636415, 415.846951

         ],  # Row 5
        [3.567734e+08, 3.163801e+08, 3.535567e+08, 327.507561, 354.497077, 375.770985

         ],  # Row 6
        [2.462875e+08, 3.428983e+08, 3.152319e+08, 238.180869, 343.100973, 330.319357

         ],  # Row 7
        [1.959801e+08, 2.959937e+08, 2.871443e+08, 212.645203, 309.279879, 306.268251

         ],  # Row 8
        [2.019911e+08, 2.981921e+08, 2.708779e+08, 238.854551, 296.793425, 297.055172

         ],  # Row 9
        [9.356954e+07, 8.335193e+07, 1.101210e+08, 21.083795, 17.649204, 22.387183
         ],  # Row 10
    ])
    # perturbation_0 = np.array([917084, 866195, 1.4e6, 0.92, 0.85, 1.384266])
    permitted_perturbations = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    threshold_vector = np.array([1e5, 1e5, 1e5, 0.1, 0.1, 0.1])
    delta_to_save = 0
    # Iterate over all initial state entries

    prev_err = np.inf
    for entry in range(6):
        if entry < 3:
            alpha = alpha_pos
            tolerance = tolerance_position
        else:
            alpha = alpha_vel
            tolerance = tolerance_velocity
        err = tolerance + 1  # initialising
        delta_x0_0 = perturbation_initialguess_array_nuove[arc_index, entry]
        delta_actual = delta_x0_0
        number_of_iterations = 0
        # big loop
        while err > tolerance:
            # Compute gradient of objective function
            delta_x0_vect = np.zeros(6, )
            delta_x0_vect[entry] += delta_actual
            small_delta_vector = np.zeros(6, )
            small_delta_vector[entry] += delta_derivative
            gradient = gradient_function(delta_x0_vect,
                                         time,
                                         state_transition_result,
                                         state_state_history_nominal_values,
                                         threshold_vector[entry],
                                         small_delta_vector)
            err_delta = object_function(delta_x0_vect, time,
                                        state_transition_result,
                                        state_state_history_nominal_values,
                                        threshold_vector[entry])
            print(gradient)

            shift = err_delta / (gradient + 1e-9)  # Add a small value to prevent division by zero
            # Initialize variables for backtracking line search
            alpha = 1.0  # Initial step size
            beta = 0.7  # Factor to reduce the step size
            improvement_threshold = 0.01  # Minimum relative improvement threshold

            if number_of_iterations > 0 and err >= prev_err * (1 - improvement_threshold):
                alpha *= beta  # Reduce step size if no significant improvement
            # updating the value
            delta_next = delta_actual - alpha * shift
            # Check if value is negative, adjust if necessary
            if delta_next < 0:
                alpha *= beta  # Reduce the step size to prevent overshooting
                delta_next = max(delta_next,
                                 delta_actual * beta)  # Ensure delta_next is positive, but less than the previous positive value

            gradient_magnitude = np.linalg.norm(gradient)
            if gradient_magnitude == 0:
                gradient_magnitude = 1e-9  # Prevent division by zero

            # Compute error
            value_vector_for_error = np.zeros(6, )
            value_vector_for_error[entry] += delta_next
            err = object_function(value_vector_for_error, time,
                                  state_transition_result,
                                  state_state_history_nominal_values,
                                  threshold_vector[entry])
            # Update delta
            prev_err = err
            delta_actual = delta_next
            number_of_iterations += 1
            print('Arc: ', arc_index, 'Entry: ', entry, 'Iteration: ',
                  number_of_iterations, 'Value: ', delta_actual, 'Error: ', err)

        permitted_perturbations[entry] = delta_actual

    perturbation_limits.append(permitted_perturbations)

for i in range(len(perturbation_limits)):
    print('-----', 'ARC', i, '-----')
    for j in range(len(perturbation_limits[i])):
        print('{:.10e}'.format((perturbation_limits[i])[j]))


###########################################################################
# SAVE DATA IN ARRAYS  ####################################################
###########################################################################
# Array for output data
perturbation_limit_PORCODIO = np.asarray(perturbation_limits)
# Array for initial guesses
initial_guesses_belle_DIOCANE = perturbation_limit_PORCODIO / 0.88
perturbation_limit_dainviare = np.transpose(perturbation_limit_PORCODIO)
np.savetxt('Question5_Results_AE4868_2024_2_5943183.dat', perturbation_limit_dainviare, fmt='%.8f')