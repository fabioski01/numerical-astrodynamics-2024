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
# RUN CODE FOR QUESTION 4 #################################################
###########################################################################

rsw_acceleration_magnitude = [0, 0, 0]

# Create body objects
bodies = create_simulation_bodies()

# Create Lambert arc state model
lambert_arc_ephemeris = get_lambert_problem_result(bodies, target_body, departure_epoch, arrival_epoch)

###########################################################################
# RUN CODE FOR QUESTION 4b ################################################
###########################################################################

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

# Solve for state transition matrix on current arc
termination_settings = propagation_setup.propagator.time_termination( arrival_epoch_with_buffer )
variational_equations_solver = propagate_variational_equations(
    departure_epoch_with_buffer,
    termination_settings,
    bodies,
    lambert_arc_ephemeris,
    use_rsw_acceleration = True)

sensitivity_matrix_history = variational_equations_solver.sensitivity_matrix_history
state_history = variational_equations_solver.state_history
lambert_history = get_lambert_arc_history(lambert_arc_ephemeris, state_history)

# I ADDED THIS
final_epoch = list(sensitivity_matrix_history.keys())[-1]
final_state_sensitivity_matrix = sensitivity_matrix_history[final_epoch]

# Retrieve final state deviation
final_state_deviation = state_history[final_epoch] - lambert_history[final_epoch]

matrix_p_finalpos = final_state_sensitivity_matrix[0:3]
matrix_p_finalpos_inverse = np.linalg.inv(matrix_p_finalpos)
final_state_deviation_onlyposition = final_state_deviation[0:3]
final_state_deviation_onlyposition = final_state_deviation_onlyposition.reshape(3,1)

# Compute low-thrust RSW acceleration to meet required final position
rsw_acceleration_magnitude = (matrix_p_finalpos_inverse)@(-final_state_deviation_onlyposition)
rsw_acceleration_magnitude = rsw_acceleration_magnitude.transpose()
rsw_acceleration_magnitude = rsw_acceleration_magnitude.flatten()

# Propagate dynamics with RSW acceleration. NOTE: use the rsw_acceleration_magnitude as
# input to the propagate_trajectory function
termination_settings_b = propagation_setup.propagator.time_termination( arrival_epoch_with_buffer )
dynamics_simulator_b = propagate_trajectory(departure_epoch_with_buffer, termination_settings_b, bodies, lambert_arc_ephemeris, use_perturbations = True, use_rsw_acceleration=True, rsw_acceleration_magnitude = rsw_acceleration_magnitude)

###########################################################################
# STILL QUESTION 4B #######################################################
###########################################################################
# Extract state history from dynamics simulator
state_history_b = dynamics_simulator_b.state_history

# Evaluate the Lambert arc model at each of the epochs in the state_history
lambert_history_b = get_lambert_arc_history( lambert_arc_ephemeris, state_history_b)

numerical_cartesian_elements_b = result2array(state_history_b)
lambert_cartesian_elements_b = result2array(lambert_history_b)

# for plotting
dependent_variables_b = dynamics_simulator_b.dependent_variable_history

# Extract time and Kepler elements from dependent variables
time_b = dependent_variables_b.keys()
time_days_b = [t / constants.JULIAN_DAY - departure_epoch_with_buffer / constants.JULIAN_DAY for t in time_b]

### CALCULATE DELTA R
r_diff_b = np.linalg.norm(numerical_cartesian_elements_b[:,1:4]-lambert_cartesian_elements_b[:,1:4], axis=1)

###########################################################################
# PLOT 4B #################################################################
###########################################################################
# PLOT 3B SUBPLOT LOG AND NONLOG
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 6))
fig.suptitle('Propagation with low-thrust RSW acceleration')
# delta r
ax1.plot(time_days_b, r_diff_b)
ax1.set_ylabel('$\Delta r$ [m]')
# ax1.set_title('Propagation with low-thrust RSW acceleration')
# ax1.set_yscale('log')
ax2.plot(time_days_b, r_diff_b)
ax2.set_ylabel('$\Delta r$ [m]')
# ax2.set_title('Propagation with low-thrust RSW acceleration')
ax2.set_yscale('log')

for ax in fig.get_axes():
    ax.set_xlabel('Time [days]')
    # ax.set_xlim([min(time_days), max(time_days)])
    ax.grid()
plt.tight_layout()
plt.show()

###########################################################################
# RUN CODE FOR QUESTION 4c ################################################
###########################################################################
half_time_epoch = (arrival_epoch_with_buffer - departure_epoch_with_buffer)/2 + departure_epoch_with_buffer
print(departure_epoch_with_buffer, half_time_epoch, arrival_epoch_with_buffer) # debug print

# Recomputing FIRST ARC until half point
# input to the propagate_trajectory function
termination_settings_c1 = propagation_setup.propagator.time_termination( half_time_epoch )
dynamics_simulator_c1 = propagate_trajectory(departure_epoch_with_buffer, termination_settings_c1, bodies, lambert_arc_ephemeris, use_perturbations = True, use_rsw_acceleration=True, rsw_acceleration_magnitude = rsw_acceleration_magnitude)
# Extract state history from dynamics simulator
state_history_c1 = dynamics_simulator_c1.state_history
# Evaluate the Lambert arc model at each of the epochs in the state_history
lambert_history_c1 = get_lambert_arc_history( lambert_arc_ephemeris, state_history_c1)

numerical_cartesian_elements_c1 = result2array(state_history_c1)
lambert_cartesian_elements_c1 = result2array(lambert_history_c1)
# for plotting
dependent_variables_c1 = dynamics_simulator_c1.dependent_variable_history

# Extract time and Kepler elements from dependent variables
time_c1 = dependent_variables_c1.keys()
time_days_c1 = [t / constants.JULIAN_DAY - departure_epoch_with_buffer / constants.JULIAN_DAY for t in time_c1]

### CALCULATE DELTA R
r_diff_c1 = np.linalg.norm(numerical_cartesian_elements_c1[:,1:4]-lambert_cartesian_elements_c1[:,1:4], axis=1)

# SECOND ARC 4C
# Solve for state transition matrix on SECOND arc. Initial state correction equal to end state of the first arc
initial_state_correction = [0,0,0,0,0,0]
initial_state_correction = numerical_cartesian_elements_c1[-1,1:]-lambert_cartesian_elements_c1[-1,1:]
# Propagation for second arc with continuity to get RSW acceleration
termination_settings_c2 = propagation_setup.propagator.time_termination( arrival_epoch_with_buffer )
variational_equations_solver_c2 = propagate_variational_equations(
    half_time_epoch,
    termination_settings,
    bodies,
    lambert_arc_ephemeris,
    initial_state_correction,
    use_rsw_acceleration = True)

sensitivity_matrix_history_c2 = variational_equations_solver_c2.sensitivity_matrix_history
state_history_c2 = variational_equations_solver_c2.state_history
lambert_history_c2 = get_lambert_arc_history(lambert_arc_ephemeris, state_history_c2)

# I ADDED THIS
final_epoch_c2 = list(sensitivity_matrix_history_c2.keys())[-1]
final_state_sensitivity_matrix_c2 = sensitivity_matrix_history_c2[final_epoch_c2]

# Retrieve final state deviation
final_state_deviation_c2 = state_history_c2[final_epoch_c2] - lambert_history_c2[final_epoch_c2]

matrix_p_finalpos_c2 = final_state_sensitivity_matrix_c2[0:3]
matrix_p_finalpos_inverse_c2 = np.linalg.inv(matrix_p_finalpos_c2)
final_state_deviation_onlyposition_c2 = final_state_deviation_c2[0:3]
final_state_deviation_onlyposition_c2 = final_state_deviation_onlyposition_c2.reshape(3,1)

# Compute low-thrust RSW acceleration to meet required final position
rsw_acceleration_magnitude_c2 = (matrix_p_finalpos_inverse_c2)@(-final_state_deviation_onlyposition_c2)
rsw_acceleration_magnitude_c2 = rsw_acceleration_magnitude_c2.transpose()
rsw_acceleration_magnitude_c2 = rsw_acceleration_magnitude_c2.flatten()

print(rsw_acceleration_magnitude)
print(rsw_acceleration_magnitude_c2)

# SECOND ARC 4C
# Propagate dynamics with RSW acceleration. NOTE: use the rsw_acceleration_magnitude as input to the propagate_trajectory function
termination_settings_c2final = propagation_setup.propagator.time_termination( arrival_epoch_with_buffer )
dynamics_simulator_c2final = propagate_trajectory(half_time_epoch, termination_settings_c2final, bodies, lambert_arc_ephemeris, use_perturbations = True, initial_state_correction = initial_state_correction, use_rsw_acceleration=True, rsw_acceleration_magnitude = rsw_acceleration_magnitude_c2)

state_history_c2final = dynamics_simulator_c2final.state_history

# Evaluate the Lambert arc model at each of the epochs in the state_history
lambert_history_c2final = get_lambert_arc_history( lambert_arc_ephemeris, state_history_c2final)

numerical_cartesian_elements_c2final = result2array(state_history_c2final)
lambert_cartesian_elements_c2final = result2array(lambert_history_c2final)

# for plotting
dependent_variables_c2final = dynamics_simulator_c2final.dependent_variable_history

# Extract time and Kepler elements from dependent variables
time_c2final = dependent_variables_c2final.keys()
time_days_c2final = [t / constants.JULIAN_DAY - departure_epoch_with_buffer / constants.JULIAN_DAY for t in time_c2final]

### CALCULATE DELTA R
r_diff_c2final = np.linalg.norm(numerical_cartesian_elements_c2final[:,1:4]-lambert_cartesian_elements_c2final[:,1:4], axis=1)

###########################################################################
# PLOT 4C #################################################################
###########################################################################
# PLOT 4C SUBPLOT LOG AND NONLOG
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 6))
fig.suptitle('Propagation with low-thrust RSW acceleration')
# delta r
ax1.plot(time_days_c1, r_diff_c1)
ax1.plot(time_days_c2final, r_diff_c2final)
ax1.set_ylabel('$\Delta r$ [m]')
# ax1.set_title('Propagation with low-thrust RSW acceleration')
# ax1.set_yscale('log')
ax2.plot(time_days_c1, r_diff_c1)
ax2.plot(time_days_c2final, r_diff_c2final)
ax2.set_ylabel('$\Delta r$ [m]')
# ax2.set_title('Propagation with low-thrust RSW acceleration')
ax2.set_yscale('log')

for ax in fig.get_axes():
    ax.set_xlabel('Time [days]')
    # ax.set_xlim([min(time_days), max(time_days)])
    ax.grid()
plt.tight_layout()
plt.show()

###########################################################################
# RUN CODE FOR QUESTION 4D ################################################
###########################################################################

###########################################################################
# 4D MONTECARLO ###########################################################
###########################################################################
# Generate the random thrust accelerations
standard_deviation_montecarlo = np.linalg.norm(0.2 * rsw_acceleration_magnitude)
montecarlo_rsw_accelerations = np.column_stack((
    np.random.normal(loc=rsw_acceleration_magnitude[0], scale=standard_deviation_montecarlo, size=1000),
    np.random.normal(loc=rsw_acceleration_magnitude[1], scale=standard_deviation_montecarlo, size=1000),
    np.random.normal(loc=rsw_acceleration_magnitude[2], scale=standard_deviation_montecarlo, size=1000)
))
montecarlo_rsw_accelerations_secondarc = np.empty_like(montecarlo_rsw_accelerations)

termination_settings = propagation_setup.propagator.time_termination(half_time_epoch, True)

for i in range(1000):
    dynamics_simulator_loop = propagate_trajectory(
        departure_epoch_with_buffer,
        termination_settings,
        bodies,
        lambert_arc_ephemeris,
        use_perturbations=True,
        use_rsw_acceleration=True,
        rsw_acceleration_magnitude=montecarlo_rsw_accelerations[i]
    )

    state_history_loop = dynamics_simulator_loop.state_history
    lambert_history_loop = get_lambert_arc_history(lambert_arc_ephemeris, state_history_loop)

    numerical_cartesian_elements_loop = result2array(state_history_loop)
    lambert_cartesian_elements_loop = result2array(lambert_history_loop)

    # Solve for state transition matrix on SECOND arc. Initial state correction equal to end state of the first arc
    initial_state_correction_loop = [0, 0, 0, 0, 0, 0]
    initial_state_correction_loop = numerical_cartesian_elements_loop[-1, 1:] - lambert_cartesian_elements_loop[-1, 1:]

    # second arc
    termination_settings = propagation_setup.propagator.time_termination(arrival_epoch_with_buffer)

    variational_equations_solver = propagate_variational_equations(
        half_time_epoch,
        termination_settings,
        bodies,
        lambert_arc_ephemeris,
        initial_state_correction=initial_state_correction_loop,
        use_rsw_acceleration=True,
    )

    sensitivity_matrix_history = variational_equations_solver.sensitivity_matrix_history
    state_history = variational_equations_solver.state_history
    lambert_history = get_lambert_arc_history(lambert_arc_ephemeris, state_history)

    final_epoch = list(sensitivity_matrix_history.keys())[-1]
    final_state_sensitivity_matrix = sensitivity_matrix_history[final_epoch]

    # Retrieve final state deviation
    final_state_deviation = state_history[final_epoch] - lambert_history[final_epoch]

    # Compute low-thrust RSW acceleration to meet required final position (second arc)
    montecarlo_rsw_accelerations_secondarc[i] = np.linalg.solve(final_state_sensitivity_matrix[:3],
                                                                -final_state_deviation[:3])

    # Calculate the percentage completion
    percent_complete = (i + 1) / 10

    # Create the progress bar
    bar_length = 50  # Modify this to change the progress bar length
    filled_length = int(bar_length * i // 999)
    bar = '█' * filled_length + '-' * (bar_length - filled_length)

    # Print the progress bar
    print(f'\r|{bar}| {percent_complete:.2f}% Complete', end='\r')

    # When iteration is complete
    if i == 1000 - 1:
        print(f'\r|{bar}| 100.00% Complete')  # Ensure the final print is not overwritten

np.savetxt('./SimulationOutput/Q4c_monte_carlo_accelerations',
           np.hstack((montecarlo_rsw_accelerations, montecarlo_rsw_accelerations_secondarc)))

###########################################################################
# 4D MONTECARLO ONLY DATA LOAD ############################################
###########################################################################
loaded_montecarlo_data = np.loadtxt('./SimulationOutput/Q4c_monte_carlo_accelerations')

montecarlo_rsw_accelerations = loaded_montecarlo_data[:, :3]
montecarlo_rsw_accelerations_secondarc = loaded_montecarlo_data[:, 3:]

###########################################################################
# 4D.i PLOTTING ###########################################################
###########################################################################
import matplotlib.ticker as mticker
from tudatpy.astro import frame_conversion

# PART D.i
# To assess the quality of the resulting orbits, plot (||p1||+||p2||)/2 (the average thrust level), against ||p1−p(b)|| (the deviation from the initial guess).
average_thrust_level_d1 = 0.5*(np.linalg.norm(montecarlo_rsw_accelerations, axis=1) + np.linalg.norm(montecarlo_rsw_accelerations_secondarc, axis=1))[np.argsort(np.linalg.norm(montecarlo_rsw_accelerations - rsw_acceleration_magnitude, axis=1))]
deviation_from_initial_guess_d1 = np.linalg.norm(montecarlo_rsw_accelerations - rsw_acceleration_magnitude, axis=1)[np.argsort(np.linalg.norm(montecarlo_rsw_accelerations - rsw_acceleration_magnitude, axis=1))]

fig, (ax1) = plt.subplots(1, 1, figsize=(9, 9))
# fig.suptitle('$||p_1||+||p_2||$ (the average thrust level), against $||p_1 − p^{(b)}||$ (the deviation from the initial guess)')
# delta r
ax1.plot(deviation_from_initial_guess_d1, average_thrust_level_d1)
ax1.set_ylabel('Average thrust level $[m/s^2]$')
ax1.set_xlabel('$||p_1 − p^{(b)}    ||$ $[m/s^2]$')
# ax1.set_title('(||p1||+||p2||) (the average thrust level), against ||p1−p(b)|| (the deviation from the initial guess)')
# ax1.set_yscale('log')
formatter = mticker.ScalarFormatter(useMathText=True)
formatter.set_scientific(True)
formatter.set_powerlimits((-4, 4))
ax1.yaxis.set_major_formatter(formatter)

for ax in fig.get_axes():
    #ax.set_xlim([min(time_days), max(time_days)])
    ax.grid()
plt.tight_layout()
plt.show()

###########################################################################
# 4D.ii ###################################################################
###########################################################################
# Plot the thrust acceleration components as a function of time for the model under (b) and the optimal (lowest ||p1||+||p2||) found here.

# finding index of (lowest ||p1||+||p2||)
opt_index = np.argmin(np.linalg.norm(montecarlo_rsw_accelerations, axis=1) + np.linalg.norm(montecarlo_rsw_accelerations_secondarc, axis=1))
optimum_rsw_acceleration_magnitude_1 = montecarlo_rsw_accelerations[opt_index] # optimum p1 value
optimum_rsw_acceleration_magnitude_2 = montecarlo_rsw_accelerations_secondarc[opt_index] # optimum p2 value

print(optimum_rsw_acceleration_magnitude_1)
print(optimum_rsw_acceleration_magnitude_2)

# Part d.ii propagating with optimal rsw
# first arc
termination_settings_d2_first = propagation_setup.propagator.time_termination(half_time_epoch, True)
dynamics_simulator_d2_first = propagate_trajectory(
    departure_epoch_with_buffer,
    termination_settings_d2_first,
    bodies,
    lambert_arc_ephemeris,
    use_perturbations=True,
    use_rsw_acceleration=True,
    rsw_acceleration_magnitude = optimum_rsw_acceleration_magnitude_1
)

state_history_d2_first = dynamics_simulator_d2_first.state_history
lambert_history_d2_first = get_lambert_arc_history(lambert_arc_ephemeris, state_history_d2_first)

numerical_cartesian_elements_d2_first = result2array(state_history_d2_first)
lambert_cartesian_elements_d2_first = result2array(lambert_history_d2_first)

initial_state_correction_d2_first = [0,0,0,0,0,0]
initial_state_correction_d2_first = numerical_cartesian_elements_d2_first[-1,1:]-lambert_cartesian_elements_d2_first[-1,1:]

# second arc
termination_settings_d2_second = propagation_setup.propagator.time_termination(arrival_epoch_with_buffer)

dynamics_simulator_d2_second = propagate_trajectory(
    half_time_epoch,
    termination_settings_d2_second,
    bodies,
    lambert_arc_ephemeris,
    initial_state_correction = initial_state_correction_d2_first,
    use_perturbations=True,
    use_rsw_acceleration=True,
    rsw_acceleration_magnitude = optimum_rsw_acceleration_magnitude_2
)

state_history_d2_second = dynamics_simulator_d2_second.state_history
lambert_history_d2_second = get_lambert_arc_history(lambert_arc_ephemeris, state_history_d2_second)

numerical_cartesian_elements_d2_second = result2array(state_history_d2_second)
lambert_cartesian_elements_d2_second = result2array(lambert_history_d2_second)

# for plotting
dependent_variables_d2first = dynamics_simulator_d2_first.dependent_variable_history
dependent_variables_d2second = dynamics_simulator_d2_second.dependent_variable_history

# Extract time and Kepler elements from dependent variables
# first optimum arc
time_d2first = dependent_variables_d2first.keys()
time_days_d2first = [t / constants.JULIAN_DAY - departure_epoch_with_buffer / constants.JULIAN_DAY for t in time_c1]
# second optimum arc
time_d2second = dependent_variables_d2second.keys()
time_days_d2second = [t / constants.JULIAN_DAY - departure_epoch_with_buffer / constants.JULIAN_DAY for t in
                     time_d2second]

### CALCULATE DELTA R. first and second optimum arc
r_diff_d2first = np.linalg.norm(numerical_cartesian_elements_d2_first[:,1:4]-lambert_cartesian_elements_d2_first[:,1:4], axis=1)
r_diff_d2second = np.linalg.norm(numerical_cartesian_elements_d2_second[:, 1:4] - lambert_cartesian_elements_d2_second[:, 1:4], axis=1)

###########################################################################
# PLOT 4DII SAFETY CHECK ##################################################
###########################################################################
# PLOT 4Dii SUBPLOT LOG AND NONLOG
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 6))
fig.suptitle('Propagation with low-thrust RSW acceleration OPTIMAL (lowest ||p1||+||p2||)')
# delta r
ax1.plot(time_days_d2first, r_diff_d2first)
ax1.plot(time_days_d2second, r_diff_d2second)
ax1.set_ylabel('$\Delta r$ [m]')
#ax1.set_title('Propagation with low-thrust RSW acceleration')
# ax1.set_yscale('log')
ax2.plot(time_days_d2first, r_diff_d2first)
ax2.plot(time_days_d2second, r_diff_d2second)
ax2.set_ylabel('$\Delta r$ [m]')
#ax2.set_title('Propagation with low-thrust RSW acceleration')
ax2.set_yscale('log')

for ax in fig.get_axes():
    ax.set_xlabel('Time [days]')
    #ax.set_xlim([min(time_days), max(time_days)])
    ax.grid()
plt.tight_layout()
plt.show()

###########################################################################
# PLOT 4DII ###############################################################
###########################################################################
length_of_initial = len(state_history_b)
xyz_components_d2_initial_rsw = np.zeros((length_of_initial, 3))  # nx3 matrix
# for each row (1,3) * (3,3) output is a 1,3
xyz_components_d2_optimal_rsw_first = np.zeros((len(state_history_d2_first.keys()), 3))
xyz_components_d2_optimal_rsw_second = np.zeros((len(state_history_d2_second.keys()), 3))

cartesian_states_b_for_d2plot = numerical_cartesian_elements_b[:, 1:]
cartesian_states_d2first_for_d2plot = numerical_cartesian_elements_d2_first[:, 1:]
cartesian_states_d2second_for_d2plot = numerical_cartesian_elements_d2_second[:, 1:]

for i in range(len(list(state_history_b.keys()))):
    xyz_components_d2_initial_rsw[i] = frame_conversion.rsw_to_inertial_rotation_matrix(
        cartesian_states_b_for_d2plot[i]) @ rsw_acceleration_magnitude
for i in range(len(list(state_history_d2_first.keys()))):
    xyz_components_d2_optimal_rsw_first[i] = frame_conversion.rsw_to_inertial_rotation_matrix(
        cartesian_states_d2first_for_d2plot[i]) @ optimum_rsw_acceleration_magnitude_1
for i in range(len(list(state_history_d2_second.keys()))):
    xyz_components_d2_optimal_rsw_second[i] = frame_conversion.rsw_to_inertial_rotation_matrix(
        cartesian_states_d2second_for_d2plot[i]) @ optimum_rsw_acceleration_magnitude_2

fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(9, 6), sharex=True)
# fig.suptitle('Thrust acceleration components as a function of time for the model\nunder under part(b) and the optimal (lowest $||p_1||+||p_2||$) found')
# xyz plot
ax1.plot(time_days_b, xyz_components_d2_initial_rsw[:, 0], label='Model under b point')
ax1.plot(time_days_d2first, xyz_components_d2_optimal_rsw_first[:, 0], label='Optimal 1st arc', linestyle='--')
ax1.plot(time_days_d2second, xyz_components_d2_optimal_rsw_second[:, 0], label='Optimal 2nd arc')
ax1.set_ylabel('$x$ component $[m/s^2]$')

ax2.plot(time_days_b, xyz_components_d2_initial_rsw[:, 1])
ax2.plot(time_days_d2first, xyz_components_d2_optimal_rsw_first[:, 1], linestyle='--')
ax2.plot(time_days_d2second, xyz_components_d2_optimal_rsw_second[:, 1])
ax2.set_ylabel('$y$ component $[m/s^2]$')

ax3.plot(time_days_b, xyz_components_d2_initial_rsw[:, 2])
ax3.plot(time_days_d2first, xyz_components_d2_optimal_rsw_first[:, 2], linestyle='--')
ax3.plot(time_days_d2second, xyz_components_d2_optimal_rsw_second[:, 2])
ax3.set_ylabel('$z$ component $[m/s^2]$')
ax3.set_xlabel('Time [days]')
for ax in fig.get_axes():
    # ax.set_xlabel('Time [days]')
    # ax.set_xlim([min(time_days), max(time_days)])
    ax.grid()
# plt.tight_layout()
# Adding a single legend to the figure. Adjust the position as necessary.
fig.legend(loc='upper center', bbox_to_anchor=(0.5, 0.05), ncol=3, frameon=False)
plt.show()