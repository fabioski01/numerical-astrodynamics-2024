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
# RUN CODE FOR QUESTION 3 #################################################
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
departure_epoch_with_buffer = dependent_variables_in_array[index_soi_earth, 0]
arrival_epoch_with_buffer = dependent_variables_in_array[index_soi_venus, 0]

departure_epoch = departure_epoch_with_buffer
arrival_epoch = arrival_epoch_with_buffer

###########################################################################
# Setting up the for loop  ################################################
###########################################################################
# Compute number of arcs and arc length
number_of_arcs = 10
arc_length = (arrival_epoch-departure_epoch)/number_of_arcs
# Creating lists for later appending data
time_storage = []
r_diff_storage = []
r_diff_storage_c = []
r_diff_storage_3 = []
iteration_counter_pairs = []
numstate_arc_perdat = []
numtime_arc_perdat = []
state_arc_3d = []
delta_v_d = []

###########################################################################
# MULTI-ARC PROPAGATION ###################################################
###########################################################################
# Compute relevant parameters (dynamics, state transition matrix, Delta V) for each arc
for arc_index in range(number_of_arcs):

    # Compute initial and final time for arc
    current_arc_initial_time = departure_epoch + arc_index * arc_length
    current_arc_final_time = arrival_epoch - (9 - arc_index) * arc_length
    # current_arc_final_time = departure_epoch + (arc_index+1)*arc_length

    ###########################################################################
    # RUN CODE FOR QUESTION 3a ################################################
    ###########################################################################

    # Propagate dynamics on current arc (use propagate_trajectory function)
    termination_settings_current = propagation_setup.propagator.time_termination(current_arc_final_time, True)
    dynamics_simulator_current = propagate_trajectory(current_arc_initial_time, termination_settings_current, bodies,
                                                      lambert_arc_ephemeris, use_perturbations=True)

    state_history = dynamics_simulator_current.state_history
    lambert_history = get_lambert_arc_history(lambert_arc_ephemeris, state_history)

    #### ADDING STUFF HERE
    numerical_cartesian_elements = result2array(state_history)
    lambert_cartesian_elements = result2array(lambert_history)

    # for plotting
    dependent_variables = dynamics_simulator_current.dependent_variable_history
    # Extract time and Kepler elements from dependent variables

    time = dependent_variables.keys()
    # time_days = [t / constants.JULIAN_DAY - current_arc_initial_time / constants.JULIAN_DAY for t in time]
    time_days = [t / constants.JULIAN_DAY - departure_epoch / constants.JULIAN_DAY for t in time]
    ### CALCULATE DELTA R
    r_diff = np.linalg.norm(numerical_cartesian_elements[:, 1:4] - lambert_cartesian_elements[:, 1:4], axis=1)

    for r_diff_value, time_instant in zip(r_diff, time_days):
        # Adjust the time_instant with the time_offset
        adjusted_time = time_instant

        # Append r_diff_value and adjusted_time as a tuple to r_diff_storage
        r_diff_storage.append((r_diff_value, adjusted_time))

    #### for the dat file
    numerical_state_fordat = np.asarray(list(state_history.values()))
    time_arc_fordat = np.asarray(list(state_history.keys()))

    numstate_arc_perdat.append(numerical_state_fordat)
    numtime_arc_perdat.append(time_arc_fordat)

    ###########################################################################
    # RUN CODE FOR QUESTION 3c ################################################
    ###########################################################################
    # Note: for question 3e, part of the code below will be put into a loop
    # for the requested iterations

    # Solve for state transition matrix on current arc
    termination_settings = propagation_setup.propagator.time_termination(current_arc_final_time, True)
    variational_equations_solver = propagate_variational_equations(current_arc_initial_time,
                                                                   termination_settings, bodies,
                                                                   lambert_arc_ephemeris)
    state_transition_matrix_history = variational_equations_solver.state_transition_matrix_history
    # Get final state transition matrix (and its inverse)
    final_epoch = list(state_transition_matrix_history.keys())[-1]
    final_state_transition_matrix = state_transition_matrix_history[final_epoch]

    # Retrieve final state deviation
    final_state_deviation = state_history[final_epoch] - lambert_history[final_epoch]

    matrix_initvel_finalpos = final_state_transition_matrix[0:3, 3:6]
    matrix_initvel_finalpos_inverse = np.linalg.inv(matrix_initvel_finalpos)
    final_state_deviation_onlyposition = final_state_deviation[0:3]
    final_state_deviation_onlyposition = final_state_deviation_onlyposition.reshape(3, 1)
    deltaV = (matrix_initvel_finalpos_inverse) @ (-final_state_deviation_onlyposition)
    # Compute required velocity change at beginning of arc to meet required final state
    # initial_state_correction = np.zeros((6,1))
    # initial_state_correction[3:,0] = deltaV[:,0]
    # initial_state_correction_miao = initial_state_correction.transpose()
    miao_bau = np.zeros(6, )
    deltaV_flattened = deltaV.flatten()  # existing (3, 1) array to a (3,) array
    miao_bau[-3:] = deltaV_flattened

    # Propagate with correction to initial state (use propagate_trajectory function),
    # and its optional initial_state_correction input
    dynamics_simulator_2 = propagate_trajectory(current_arc_initial_time, termination_settings_current, bodies,
                                                lambert_arc_ephemeris, use_perturbations=True,
                                                initial_state_correction=miao_bau)

    state_history_2 = dynamics_simulator_2.state_history
    lambert_history_2 = get_lambert_arc_history(lambert_arc_ephemeris, state_history_2)
    #
    # #### ADDING STUFF HERE
    numerical_cartesian_elements_2 = result2array(state_history_2)
    lambert_cartesian_elements_2 = result2array(lambert_history_2)

    # for plotting
    dependent_variables = dynamics_simulator_2.dependent_variable_history
    # Extract time and Kepler elements from dependent variables

    time = dependent_variables.keys()
    # time_days = [t / constants.JULIAN_DAY - current_arc_initial_time / constants.JULIAN_DAY for t in time]
    time_days = [t / constants.JULIAN_DAY - departure_epoch / constants.JULIAN_DAY for t in time]
    ### CALCULATE DELTA R
    r_diff = np.linalg.norm(numerical_cartesian_elements_2[:, 1:4] - lambert_cartesian_elements_2[:, 1:4], axis=1)

    for r_diff_value, time_instant in zip(r_diff, time_days):
        # Adjust the time_instant with the time_offset
        adjusted_time = time_instant

        # Append r_diff_value and adjusted_time as a tuple to r_diff_storage
        r_diff_storage_c.append((r_diff_value, adjusted_time))

    ###########################################################################
    # RUN CODE FOR QUESTION 3d ################################################
    ###########################################################################

    error_partd = 10E3
    number_of_iterations = 0
    dV = [0.0, 0.0, 0.0]

    while error_partd > 1 and number_of_iterations < 5:
        # Solve for state transition matrix on current arc
        correction = np.concatenate([[0.0, 0.0, 0.0], dV])

        termination_settings = propagation_setup.propagator.time_termination(current_arc_final_time,
                                                                             terminate_exactly_on_final_condition=True)
        variational_equations_solver = propagate_variational_equations(current_arc_initial_time,
                                                                       termination_settings, bodies,
                                                                       lambert_arc_ephemeris, correction)
        state_transition_matrix_history = variational_equations_solver.state_transition_matrix_history

        # Get final state transition matrix (and its inverse)
        final_epoch = list(state_transition_matrix_history.keys())[-1]
        final_state_transition_matrix = state_transition_matrix_history[final_epoch]
        # Retrieve final state deviation
        state_history = variational_equations_solver.state_history
        lambert_history = get_lambert_arc_history(lambert_arc_ephemeris, state_history)
        final_state_deviation = state_history[final_epoch] - lambert_history[final_epoch]

        matrix_initvel_finalpos = final_state_transition_matrix[0:3, 3:6]
        matrix_initvel_finalpos_inverse = np.linalg.inv(matrix_initvel_finalpos)
        final_state_deviation_onlyposition = final_state_deviation[0:3]
        dV = dV + ((matrix_initvel_finalpos_inverse) @ (-final_state_deviation_onlyposition))
        # Compute required velocity change at beginning of arc to meet required final state
        # initial_state_correction = np.zeros((6,1))
        # initial_state_correction[3:,0] = deltaV[:,0]
        # initial_state_correction_miao = initial_state_correction.transpose()
        miao_bau_3 = np.concatenate([[0.0, 0.0, 0.0], dV])

        # Propagate with correction to initial state (use propagate_trajectory function),
        # and its optional initial_state_correction input
        dynamics_simulator_3 = propagate_trajectory(current_arc_initial_time, termination_settings_current, bodies,
                                                    lambert_arc_ephemeris, use_perturbations=True,
                                                    initial_state_correction=miao_bau_3)

        state_history_3 = dynamics_simulator_3.state_history
        lambert_history_3 = get_lambert_arc_history(lambert_arc_ephemeris, state_history_3)
        #
        # #### ADDING STUFF HERE
        numerical_cartesian_elements_3 = result2array(state_history_3)
        lambert_cartesian_elements_3 = result2array(lambert_history_3)
        # for plotting
        # dependent_variables = dynamics_simulator_2.dependent_variable_history
        # Extract time and Kepler elements from dependent variables
        r_diff_3 = np.linalg.norm(numerical_cartesian_elements_3[-1, 1:4] - lambert_cartesian_elements_3[-1, 1:4])

        error_partd = r_diff_3
        number_of_iterations += 1

    # for plotting D
    dependent_variables_3 = dynamics_simulator_3.dependent_variable_history
    # Extract time and Kepler elements from dependent variables

    time_3 = dependent_variables_3.keys()
    # time_days = [t / constants.JULIAN_DAY - current_arc_initial_time / constants.JULIAN_DAY for t in time]
    time_days_3 = [t / constants.JULIAN_DAY - departure_epoch / constants.JULIAN_DAY for t in time_3]
    ### CALCULATE DELTA R
    r_diff_3ALL = np.linalg.norm(numerical_cartesian_elements_3[:, 1:4] - lambert_cartesian_elements_3[:, 1:4], axis=1)

    for r_diff_value_3, time_instant in zip(r_diff_3ALL, time_days_3):
        # Adjust the time_instant with the time_offset
        adjusted_time_3 = time_instant

        # Append r_diff_value and adjusted_time as a tuple to r_diff_storage
        r_diff_storage_3.append((r_diff_value_3, adjusted_time_3))

    #### ARRAY COUNTING ITERATIONS AND DELTA V
    iteration_counter_pairs.append([arc_index, number_of_iterations])

    # Extract data FOR PART D
    numerical_state_3 = np.asarray(list(state_history_3.values()))
    lambert_state_3 = np.asarray(list(lambert_history_3.values()))
    time_arc_3 = np.asarray(list(state_history_3.keys()))
    state_arc_3d.append(numerical_state_3)
    delta_v_d.append(dV)

###########################################################################
# Printing values for .dat file ###########################################
###########################################################################
np.set_printoptions(precision=10)
print(numtime_arc_perdat[0][0], numstate_arc_perdat[0][0]) # arc 0 initial
# print(numtime_arc_perdat[0][0])
print(numtime_arc_perdat[0][-1], numstate_arc_perdat[0][-1]) # arc 0 final
# print(numtime_arc_perdat[0][-1])
print(numtime_arc_perdat[4][0], numstate_arc_perdat[4][0]) # arc 4 initial
# print(numtime_arc_perdat[4][0])
print(numtime_arc_perdat[4][-1], numstate_arc_perdat[4][-1]) # arc 4 final
# print(numtime_arc_perdat[4][-1])

###########################################################################
# Compute actual delta V with correction for part e #######################
###########################################################################
actual_dV = [np.linalg.norm(delta_v_d[0])]
actual_error = [0]
for i in range(len(state_arc_3d) - 1):
    prec = state_arc_3d[i]
    succ = state_arc_3d[i + 1]
    actual_error.append(np.linalg.norm(prec[-1, 0:3] - succ[0, 0:3]))
    actual_dV.append(np.linalg.norm(prec[-1, 3:6] - succ[0, 3:6]))
nuovo_deltaV_vero = np.array(actual_dV)
nuovo_total_deltaV_vero = sum(actual_dV[:])
print(nuovo_deltaV_vero)

###########################################################################
# PLOTS PART A ############################################################
###########################################################################

r_diff_values, adjusted_times = zip(*r_diff_storage)

fig, (ax1) = plt.subplots(1, 1, figsize=(9, 9))
# fig.suptitle('difference between numerical and lambert Cartesian elements
# delta r
ax1.plot(adjusted_times, r_diff_values)
ax1.set_ylabel('$\Delta r $ [m]')
ax1.set_title('Arcwise propagation without $\Delta V$ corrections')
ax1.set_yscale('log')

for ax in fig.get_axes():
    ax.set_xlabel('Time [days]')
    # ax.set_xlim([min(time_days), max(time_days)])
    ax.grid()
plt.tight_layout()
plt.show()

###########################################################################
# PLOTS PART C ############################################################
###########################################################################
##### PLOT 3C LOG
r_diff_values_c, adjusted_times = zip(*r_diff_storage_c)

fig, ax1 = plt.subplots(1, 1, figsize=(9, 9))
# Define the segment length and generate colors
segment_length = len(state_history_3.keys())  # Number of points after which color should change
# colors = plt.cm.jet(np.linspace(0, 1, len(r_diff_values_3) // segment_length + 1))
colors = ['blue', 'brown', 'green', 'red', 'cyan', 'magenta', 'yellow', 'black', 'orange', 'purple', ]
# Plot each segment with a different color and dashed linestyle
for i in range(0, len(r_diff_values_c), segment_length):
    end = min(i + segment_length, len(r_diff_values_c))
    ax1.plot(adjusted_times[i:end], r_diff_values_c[i:end], color=colors[i // segment_length], linestyle='-.')
ax1.set_ylabel('$\Delta r$ [m]')
ax1.set_title('Arcwise propagation with $\Delta V$ corrections')
ax1.set_yscale('log')

for ax in fig.get_axes():
    ax.set_xlabel('Time [days]')
    ax.grid()
plt.tight_layout()
plt.show()

######### PLOT 3C SUBPLOT LOG AND NONLOG
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 6))
fig.suptitle('Arcwise propagation with $\Delta V$ corrections')
# delta r
ax1.plot(adjusted_times, r_diff_values_c)
ax1.set_ylabel('$\Delta r$ [m]')
# ax1.set_title('Arcwise propagation with $\Delta V$ corrections')
# ax1.set_yscale('log')
ax2.plot(adjusted_times, r_diff_values_c)
ax2.set_ylabel('$\Delta r$ [m]')
# ax2.set_title('Arcwise propagation with $\Delta V$ corrections$')
ax2.set_yscale('log')

for ax in fig.get_axes():
    ax.set_xlabel('Time [days]')
    # ax.set_xlim([min(time_days), max(time_days)])
    ax.grid()
plt.tight_layout()
plt.show()

###########################################################################
# PLOTS PART D ############################################################
###########################################################################
##### PLOT 3D LOG
r_diff_values_3, adjusted_times_3 = zip(*r_diff_storage_3)

fig, ax1 = plt.subplots(1, 1, figsize=(9, 9))
# Define the segment length and generate colors
segment_length = len(state_history_3.keys())  # Number of points after which color should change
# colors = plt.cm.jet(np.linspace(0, 1, len(r_diff_values_3) // segment_length + 1))
colors = ['blue', 'brown', 'green', 'red', 'cyan', 'magenta', 'yellow', 'black', 'orange', 'purple', ]
# Plot each segment with a different color and dashed linestyle
for i in range(0, len(r_diff_values_3), segment_length):
    end = min(i + segment_length, len(r_diff_values_3))
    ax1.plot(adjusted_times_3[i:end], r_diff_values_3[i:end], color=colors[i // segment_length], linestyle='-.')
ax1.set_ylabel('$\Delta r$ [m]')
ax1.set_title('Arcwise propagation with $\Delta V$ corrections, with multiple iterations until $\Delta r <1$')
ax1.set_yscale('log')

for ax in fig.get_axes():
    ax.set_xlabel('Time [days]')
    ax.grid()
plt.tight_layout()
plt.show()

######### PLOT 3D SUBPLOT LOG AND NONLOG

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 6))
fig.suptitle('Arcwise propagation with $\Delta V$ corrections, with multiple iterations until $\Delta r <1$')
# delta r
ax1.plot(adjusted_times_3, r_diff_values_3)
ax1.set_ylabel('$\Delta r$ [m]')
# ax1.set_title('Arcwise propagation with $\Delta V$ corrections')
# ax1.set_yscale('log')
ax2.plot(adjusted_times_3, r_diff_values_3, linestyle='-.')
ax2.set_ylabel('$\Delta r$ [m]')
# ax2.set_title('Arcwise propagation with $\Delta V$ corrections, with multiple iterations until $\Delta R <1$')
ax2.set_yscale('log')

for ax in fig.get_axes():
    ax.set_xlabel('Time [days]')
    # ax.set_xlim([min(time_days), max(time_days)])
    ax.grid()
plt.tight_layout()
plt.show()