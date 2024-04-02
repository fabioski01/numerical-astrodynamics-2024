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
def obj_function(delta_vect, t, transition, nominal, threshold):
    n_items = len(t)
    delta_tilde = np.zeros((n_items, 6))
    # Compute states using transition matrix
    for j in range(n_items):
        phi = transition[t[j]]
        inverse_phi = np.linalg.inv(phi)
        delta_tilde[j, :] = inverse_phi @ delta_vect
    # Compute states using numerical simulation on perturbed initial state
    term_settings = propagation_setup.propagator.time_termination(
        t[-1], True)
    dynamics_simulator = propagate_trajectory(
        t[0], term_settings, bodies,
        lambert_arc_ephemeris, use_perturbations=True,
        initial_state_correction=delta_vect)
    state_history = dynamics_simulator.state_history
    perturbed = np.asarray(list(state_history.values()))
    # Compute error
    error_vect = delta_tilde - perturbed + nominal
    if threshold > 1e3:
        error = np.linalg.norm(error_vect[:, :3], axis=1)
    else:
        error = np.linalg.norm(error_vect[:, 3:6], axis=1)

    E = np.abs(threshold - np.max(error))

    return E


def grad(delta, t, transition, nominal, threshold, small_delta):
    g = (
            (obj_function(
                delta + small_delta, t, transition, nominal, threshold) -
             obj_function(
                 delta - small_delta, t, transition, nominal, threshold)) /
            (2 * np.linalg.norm(small_delta)))

    return g


perturbation_limits = []
for arc_index in range(number_of_arcs):

    # Compute start and end time for current arc
    current_arc_initial_time = time_start + arc_index * arc_length
    current_arc_final_time = time_start + (1 + arc_index) * arc_length

    # Get propagator settings for perturbed forward arc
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
    nominal_integration_result = variational_equations_simulator.state_history
    state_nominal = np.asarray(list(nominal_integration_result.values()))
    # Computer arc initial state before applying variations
    time = list(state_transition_result.keys())
    initial_epoch = time[0]
    original_initial_state = nominal_integration_result[initial_epoch]

    ###########################################################################
    # START ANALYSIS ALGORITHM FOR QUESTION 4 #################################
    ###########################################################################

    # This vector will hold the maximum permitted initial state perturbations
    # for which the linearization
    # is valid for the current arc. The vector is initialized to 0, and
    # each of its 6 entries is computed
    # in the 6 iterations of the coming for loop (that runs over the
    # iteration variable 'entry')
    toll_pos = 1e2
    toll_vel = 1e-3
    delta_derivative = 1e-2
    alpha_pos = 1e4
    alpha_vel = 1e-1

    perturbation_initialguess_array = np.array([
        [9.165699e+05, 8.666557e+05, 1.394106e+06, 0.930211, 0.860000, 1.394398
         ],  # Row 1
        [1.114672e+07, 1.123352e+07, 375057042., 11.375210, 11.040809, 285.339139
         ],  # Row 2
        [8.877926e+06, 8.664774e+06, 7.140217e+07, 9.289373, 8.332250, 71.512669
         ],  # Row 3
        [6.749295e+06, 7.115737e+06, 4.511195e+07, 7.132560, 6.744867, 45.140551
         ],  # Row 4
        [4.936963e+06, 5.750484e+06, 3.227504e+07, 5.180724, 5.425315, 32.355276
         ],  # Row 5
        [3.653546e+06, 4.388839e+06, 2.540312e+07, 3.715772, 4.288405, 25.614680
         ],  # Row 6
        [2.909063e+06, 3.120944e+06, 2.340218e+07, 2.787432, 3.295678, 23.617950
         ],  # Row 7
        [2.551263e+06, 2.310302e+06, 2.993971e+07, 2.299020, 2.566687, 30.208601
         ],  # Row 8
        [2.264404e+06, 2.089962e+06, 1.096492e+08, 2.124807, 2.227498, 98.151087
         ],  # Row 9
        [6.184071e+05, 4.913496e+05, 7.228466e+05, 0.667270, 0.467052, 0.746702
         ],  # Row 10
    ])

    # perturbation_0 = np.array([917084, 866195, 1.4e6, 0.92, 0.85, 1.384266])
    permitted_perturbations = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    threshold_vector = np.array([1e5, 1e5, 1e5, 0.1, 0.1, 0.1])
    delta_to_save = 0
    # Iterate over all initial state entries
    for entry in range(6):
        if entry < 3:
            alpha = alpha_pos
            toll = toll_pos
        else:
            alpha = alpha_vel
            toll = toll_vel
        err = toll + 1
        # delta_x0_0 = perturbation_0[entry]
        delta_x0_0 = perturbation_initialguess_array[arc_index, entry]
        delta_prec = delta_x0_0
        niter = 0
        while err > toll:

            # Compute gradient of objective function
            delta_x0_vect = np.zeros(6, )
            delta_x0_vect[entry] += delta_prec
            small_delta_vect = np.zeros(6, )
            small_delta_vect[entry] += delta_derivative
            gradient = grad(delta_x0_vect,
                            time,
                            state_transition_result,
                            state_nominal,
                            threshold_vector[entry],
                            small_delta_vect)
            err_delta = obj_function(delta_x0_vect, time,
                                     state_transition_result,
                                     state_nominal,
                                     threshold_vector[entry])
            print(gradient)

            # Compute next iteration
            shift = err_delta / gradient
            percentage_change_shift = 0.00001  # CAN BE CHANGED lower to stay closer to the initial guesses
            if np.abs(shift / delta_prec) > 0.001:  # CAN BE CHANGED lower to stay closer to the initial guesses
                delta_succ = delta_prec * (1 - percentage_change_shift * np.sign(shift))
            else:
                delta_succ = delta_prec - shift

            # delta_succ = delta_prec - alpha*gradient
            # Compute error
            test_debugging_delta = np.zeros(6, )
            test_debugging_delta[entry] += delta_succ
            err = obj_function(test_debugging_delta, time,
                               state_transition_result,
                               state_nominal,
                               threshold_vector[entry])

            # Compute difference: UNUSED FOR NOW
            # diff = np.abs(delta_succ - delta_prec)
            # Update delta
            delta_prec = delta_succ
            niter += 1
            print('Arc: ', arc_index, 'Entry: ', entry, 'Iteration: ',
                  niter, 'Value: ', delta_prec, 'Error: ', err)

            # The value found above is (from theory) should be in the
            # proximity of the correct threshold value with a precision
            # determined by toll; in order to compute with 10% margin the
            # exact value, we compute the (100 - 10 - safety) percent

            delta_to_save = delta_prec * 0.88

        permitted_perturbations[entry] = delta_to_save

    perturbation_limits.append(permitted_perturbations)

for i in range(len(perturbation_limits)):
    print('------------- ARC ', i, ' --------------')
    for j in range(len(perturbation_limits[i])):
        print('{:.10e}'.format((perturbation_limits[i])[j]))

###########################################################################
# SAVE DATA IN ARRAYS  ####################################################
###########################################################################
# Array for output data
perturbation_limit_PORCODIO = np.asarray(perturbation_limits)
# Array for initial guesses
initial_guesses_belle_DIOCANE = perturbation_limit_PORCODIO / 0.88