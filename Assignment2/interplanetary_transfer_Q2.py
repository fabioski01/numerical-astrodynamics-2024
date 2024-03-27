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
spice.load_standard_kernels()

# Define directory where simulation output will be written
output_directory = "./SimulationOutput/"

###########################################################################
# RUN CODE FOR QUESTION 2 #################################################
###########################################################################

# Create body objects
bodies = create_simulation_bodies()

# Create Lambert arc state model
lambert_arc_ephemeris = get_lambert_problem_result(bodies, target_body, departure_epoch, arrival_epoch)


"""
case_i: The initial and final propagation time equal to the initial and final times of the Lambert arc.
case_ii: The initial and final propagation time shifted forward and backward in time, respectively, by ∆t=1 hour.
case_iii: The initial and final propagation time shifted forward and backward in time, respectively, by ∆t such that we start/end on the sphere of influence

"""
# List cases to iterate over. STUDENT NOTE: feel free to modify if you see fit
cases = ['case_i', 'case_ii', 'case_iii']

# Run propagation for each of cases i-iii
# for case in cases:
#     # Define the initial and final propagation time for the current case
#     departure_epoch_with_buffer = departure_epoch + 3600
#     arrival_epoch_with_buffer = arrival_epoch - 3600
#
#     # Perform propagation
#     termination_settings = propagation_setup.propagator.time_termination(arrival_epoch)
#     dynamics_simulator = propagate_trajectory(departure_epoch, termination_settings, bodies, lambert_arc_ephemeris,
#                                               use_perturbations=True)
#     write_propagation_results_to_file(
#         dynamics_simulator, lambert_arc_ephemeris, "Q2a_" + str(cases.index(case)), output_directory)
#     if case == 'case_i':
#
#     # For case ii, run propagation forward and backward from mid-point
#     if case == 'case_ii':
#         #askm


###########################################################################
# CASE i ##################################################################
###########################################################################

# Create propagation settings and propagate dynamics
termination_settings = propagation_setup.propagator.time_termination( arrival_epoch )
dynamics_simulator = propagate_trajectory( departure_epoch, termination_settings, bodies, lambert_arc_ephemeris, use_perturbations = True)

# # Write results to file
# write_propagation_results_to_file(
#     dynamics_simulator, lambert_arc_ephemeris, "Q1",output_directory)

# Extract state history from dynamics simulator
state_history = dynamics_simulator.state_history

# Evaluate the Lambert arc model at each of the epochs in the state_history
lambert_history = get_lambert_arc_history( lambert_arc_ephemeris, state_history)

numerical_cartesian_elements = result2array(state_history)
lambert_cartesian_elements = result2array(lambert_history)

# for plotting
dependent_variables = dynamics_simulator.dependent_variable_history
# Extract time and Kepler elements from dependent variables
#kepler_elements = np.vstack(list(dependent_variables.values()))
time = dependent_variables.keys()
time_days = [t / constants.JULIAN_DAY - departure_epoch / constants.JULIAN_DAY for t in time]

### CALCULATE DELTA R
# x_pos_diff = numerical_cartesian_elements[:, 1] - lambert_cartesian_elements[:,1]
# y_pos_diff = numerical_cartesian_elements[:, 2] - lambert_cartesian_elements[:,2]
# z_pos_diff = (numerical_cartesian_elements[:, 3]) - lambert_cartesian_elements[:,3]
r_diff = np.linalg.norm(numerical_cartesian_elements[:,1:4]-lambert_cartesian_elements[:,1:4], axis=1)

v_diff = np.linalg.norm(numerical_cartesian_elements[:,4:7]-lambert_cartesian_elements[:,4:7], axis=1)

# getting acceleration
# acceleration from lambert
positions_sc_sun = lambert_cartesian_elements[:,1:4]
acceleration_comput_lambert = np.empty(positions_sc_sun.shape, dtype=np.float64)

acceleration_comput_norm_squared = (np.linalg.norm(positions_sc_sun, axis=1))**3
acceleration_comput_norm_squared = acceleration_comput_norm_squared.reshape(-1, 1)
mu_sun = bodies.get("Sun").gravitational_parameter

acceleration_comput_lambert = (mu_sun/acceleration_comput_norm_squared)*positions_sc_sun

# acceleration from dependent variables
dependent_variables_in_array = result2array(dependent_variables)
a_diff = np.linalg.norm(dependent_variables_in_array[:,12:15]-acceleration_comput_lambert[:], axis=1)

fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(9, 9))
#fig.suptitle('difference between numerical and lambert Cartesian elements
# delta r
ax1.plot(time_days, r_diff)
ax1.set_ylabel('$\Delta r$')
ax1.set_title('Case i [m]')
# delta v
ax2.plot(time_days, v_diff)
ax2.set_ylabel('$\Delta v$')
# delta a
ax3.plot(time_days, a_diff)
ax3.set_ylabel('$\Delta a$')

for ax in fig.get_axes():
    ax.set_xlabel('Time [days]')
    #ax.set_xlim([min(time_days), max(time_days)])
    ax.grid()
plt.tight_layout()
plt.show()

write_propagation_results_to_file(
    dynamics_simulator, lambert_arc_ephemeris, "Q2a_0", output_directory)


###########################################################################
# CASE ii #################################################################
###########################################################################

# Define the initial and final propagation time for the current case
departure_epoch_with_buffer = departure_epoch + 3600
arrival_epoch_with_buffer = arrival_epoch - 3600

# Create propagation settings and propagate dynamics
termination_settings_2 = propagation_setup.propagator.time_termination( arrival_epoch_with_buffer )
dynamics_simulator_2 = propagate_trajectory( departure_epoch_with_buffer, termination_settings_2, bodies, lambert_arc_ephemeris, use_perturbations = True)

# # Write results to file
# write_propagation_results_to_file(
#     dynamics_simulator, lambert_arc_ephemeris, "Q1",output_directory)

# Extract state history from dynamics simulator
state_history_2 = dynamics_simulator_2.state_history

# Evaluate the Lambert arc model at each of the epochs in the state_history
lambert_history_2 = get_lambert_arc_history( lambert_arc_ephemeris, state_history_2)

numerical_cartesian_elements_2 = result2array(state_history_2)
lambert_cartesian_elements_2 = result2array(lambert_history_2)

# for plotting
dependent_variables_2 = dynamics_simulator_2.dependent_variable_history
# Extract time and Kepler elements from dependent variables
#kepler_elements = np.vstack(list(dependent_variables.values()))
time_2 = dependent_variables_2.keys()
time_days_2 = [t / constants.JULIAN_DAY - departure_epoch_with_buffer / constants.JULIAN_DAY for t in time_2]

### CALCULATE DELTA R
# x_pos_diff = numerical_cartesian_elements[:, 1] - lambert_cartesian_elements[:,1]
# y_pos_diff = numerical_cartesian_elements[:, 2] - lambert_cartesian_elements[:,2]
# z_pos_diff = (numerical_cartesian_elements[:, 3]) - lambert_cartesian_elements[:,3]
r_diff_2 = np.linalg.norm(numerical_cartesian_elements_2[:,1:4]-lambert_cartesian_elements_2[:,1:4], axis=1)

v_diff_2 = np.linalg.norm(numerical_cartesian_elements_2[:,4:7]-lambert_cartesian_elements_2[:,4:7], axis=1)

# getting acceleration
# acceleration from lambert
positions_sc_sun_2 = lambert_cartesian_elements_2[:,1:4]
acceleration_comput_lambert_2 = np.empty(positions_sc_sun_2.shape, dtype=np.float64)

acceleration_comput_norm_squared_2 = (np.linalg.norm(positions_sc_sun_2, axis=1))**3
acceleration_comput_norm_squared_2 = acceleration_comput_norm_squared_2.reshape(-1, 1)
mu_sun = bodies.get("Sun").gravitational_parameter

acceleration_comput_lambert_2 = (mu_sun/acceleration_comput_norm_squared_2)*positions_sc_sun_2

# acceleration from dependent variables
dependent_variables_in_array_2 = result2array(dependent_variables_2)
a_diff_2 = np.linalg.norm(dependent_variables_in_array_2[:,12:15]-acceleration_comput_lambert_2[:], axis=1)

fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(9, 9))
#fig.suptitle('difference between numerical and lambert Cartesian elements
# delta r
ax1.plot(time_days_2, r_diff_2)
ax1.set_ylabel('$\Delta r$')
ax1.set_title('Case i [m]')
# delta v
ax2.plot(time_days_2, v_diff_2)
ax2.set_ylabel('$\Delta v$')
# delta a
ax3.plot(time_days_2, a_diff_2)
ax3.set_ylabel('$\Delta a$')

for ax in fig.get_axes():
    ax.set_xlabel('Time [days]')
    #ax.set_xlim([min(time_days), max(time_days)])
    ax.grid()
plt.tight_layout()
plt.show()

write_propagation_results_to_file(
    dynamics_simulator_2, lambert_arc_ephemeris, "Q2a_1", output_directory)

###########################################################################
# CASE iii #################################################################
###########################################################################

############# FOR DEPARTURE FROM SOI OF EARTH
mu_sun = bodies.get_body('Sun').gravitational_parameter
lambert_arc_cartesian = result2array(lambert_history)

earth_initial_kep = element_conversion.cartesian_to_keplerian(
    spice.get_body_cartesian_state_at_epoch(
        target_body_name="Earth",
        observer_body_name="Sun",
        reference_frame_name=global_frame_orientation,
        aberration_corrections="NONE",
        ephemeris_time=departure_epoch), mu_sun)

a_earth = earth_initial_kep[0]

earth_soi = (a_earth *
             (bodies.get_body('Earth').mass /
              bodies.get_body('Sun').mass)**0.4)

# earth_eph = environment_setup.create_body_ephemeris(
#     environment_setup.ephemeris.keplerian(
#         earth_initial_kep, departure_epoch, mu_sun), 'Earth')
# earth_cartesian = np.asarray([earth_eph.cartesian_state(t) for t in time])
earth_cartesian = np.vstack([spice.get_body_cartesian_state_at_epoch(
        target_body_name="Earth",
        observer_body_name="Sun",
        reference_frame_name=global_frame_orientation,
        aberration_corrections="NONE",
        ephemeris_time=t).reshape(1, 6) for t in time])

# Looking for exit/enter SOI
# Earth SOI
dummy1 = np.linalg.norm(
            earth_cartesian[0, 0:3] -
            lambert_arc_cartesian[0, 1:4])
flag_earth = -1
for i in range(len(time)):
    if np.linalg.norm(
            earth_cartesian[i, 0:3] -
            lambert_arc_cartesian[i, 1:4]) > earth_soi:
        flag_earth = i
        break
#delta_start = time[flag_earth] - time[0]
departure_epoch_3 = dependent_variables_in_array[flag_earth, 0]

############# FOR ARRIVAL AT SOI OF VENUS
from tudatpy.numerical_simulation import propagation_setup
# Set dependent variable termination setting
termination_variable = propagation_setup.dependent_variable.altitude( "Spacecraft", "Venus" )
# Create altitude-based termination setting
altitude_termination_settings = propagation_setup.propagator.dependent_variable_termination(
  dependent_variable_settings = termination_variable,
  limit_value = 616000E3-6051.8E3, # Venus R_SOI is 1,011,000 km - venus radius of 6051.8km
  use_as_lower_limit = True)

# Set cpu termination time
cpu_termination_time = 120.0
# Create cpu time termination setting
cpu_termination_settings = propagation_setup.propagator.cpu_time_termination( cpu_termination_time )

# Set simulation termination time
termination_time = arrival_epoch
# Create simulation time termination setting
time_termination_settings = propagation_setup.propagator.time_termination( termination_time )

# Store termination setting objects in a list
termination_settings_list = [altitude_termination_settings, cpu_termination_settings, time_termination_settings]

# Create hybrid termination settings
termination_settings_3 = propagation_setup.propagator.hybrid_termination( termination_settings_list, fulfill_single_condition = True )



#################
# Define the initial and final propagation time for the current case
departure_epoch_with_buffer3 = departure_epoch_3 #something so that it starts ON the SOI of Earth
# arrival_epoch_with_buffer = arrival_epoch #something so that it ends ON the SOI of Venus

# Create propagation settings and propagate dynamics
#termination_settings = propagation_setup.propagator.time_termination( arrival_epoch_with_buffer )
dynamics_simulator_3 = propagate_trajectory( departure_epoch_with_buffer3, termination_settings_3, bodies, lambert_arc_ephemeris, use_perturbations = True)

# # Write results to file
# write_propagation_results_to_file(
#     dynamics_simulator, lambert_arc_ephemeris, "Q1",output_directory)

# Extract state history from dynamics simulator
state_history_3 = dynamics_simulator_3.state_history

# Evaluate the Lambert arc model at each of the epochs in the state_history
lambert_history_3 = get_lambert_arc_history( lambert_arc_ephemeris, state_history_3)

numerical_cartesian_elements_3 = result2array(state_history_3)
lambert_cartesian_elements_3 = result2array(lambert_history_3)

# for plotting
dependent_variables_3 = dynamics_simulator_3.dependent_variable_history
# Extract time and Kepler elements from dependent variables

time_3 = dependent_variables_3.keys()
time_days_3 = [t / constants.JULIAN_DAY - departure_epoch_with_buffer3 / constants.JULIAN_DAY for t in time_3]

### CALCULATE DELTA R
r_diff_3 = np.linalg.norm(numerical_cartesian_elements_3[:,1:4]-lambert_cartesian_elements_3[:,1:4], axis=1)

v_diff_3 = np.linalg.norm(numerical_cartesian_elements_3[:,4:7]-lambert_cartesian_elements_3[:,4:7], axis=1)

# a_diff =
# getting acceleration
# acceleration from lambert
positions_sc_sun_3 = lambert_cartesian_elements_3[:,1:4]
acceleration_comput_lambert_3 = np.empty(positions_sc_sun_3.shape, dtype=np.float64)

acceleration_comput_norm_squared_3 = (np.linalg.norm(positions_sc_sun_3, axis=1))**3
acceleration_comput_norm_squared_3 = acceleration_comput_norm_squared_3.reshape(-1, 1)
mu_sun = bodies.get("Sun").gravitational_parameter

acceleration_comput_lambert_3 = (mu_sun/acceleration_comput_norm_squared_3)*positions_sc_sun_3

# acceleration from dependent variables
dependent_variables_in_array_3 = result2array(dependent_variables_3)
a_diff_3 = np.linalg.norm(dependent_variables_in_array_3[:,12:15]-acceleration_comput_lambert_3[:], axis=1)



fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(9, 9))
#fig.suptitle('difference between numerical and lambert Cartesian elements
# delta r
ax1.plot(time_days_3, r_diff_3)
ax1.set_ylabel('$\Delta r$')
ax1.set_title('Case iii [m]')
# delta v
ax2.plot(time_days_3, v_diff_3)
ax2.set_ylabel('$\Delta v$')
# delta a
ax3.plot(time_days_3, a_diff_3)
ax3.set_ylabel('$\Delta a$')

for ax in fig.get_axes():
    ax.set_xlabel('Time [days]')
    #ax.set_xlim([min(time_days), max(time_days)])
    ax.grid()
plt.tight_layout()
plt.show()

write_propagation_results_to_file(
    dynamics_simulator_3, lambert_arc_ephemeris, "Q2a_2", output_directory)


######## PLOTTING EVERYTHING TOGETHER
fig, ((ax1, ax4, ax7),(ax2, ax5, ax8),(ax3, ax6, ax9)) = plt.subplots(3, 3, figsize=(9, 9))
#fig.suptitle('difference between numerical and lambert Cartesian elements
# CASE I
# delta r
ax1.plot(time_days, r_diff)
ax1.set_ylabel('$\Delta r [m]$')
ax1.set_title('Case i')
ax1.set_yscale('log')
# delta v
ax2.plot(time_days, v_diff)
ax2.set_ylabel('$\Delta v [m/s]$')
ax2.set_yscale('log')
# delta a
ax3.plot(time_days, a_diff)
ax3.set_ylabel('$\Delta a [m/s^2]$')
ax3.set_yscale('log')
# CASE II
# delta r
ax4.plot(time_days_2, r_diff_2)
#ax4.set_ylabel('$\Delta r [m]$')
ax4.set_title('Case ii')
ax4.set_yscale('log')
# delta v
ax5.plot(time_days_2, v_diff_2)
ax5.set_yscale('log')
#ax5.set_ylabel('$\Delta v [m/s]$')
# delta a
ax6.plot(time_days_2, a_diff_2)
ax6.set_yscale('log')
#ax6.set_ylabel('$\Delta a [m/s^2]$')
# CASE III
# delta r
ax7.plot(time_days_3, r_diff_3)
ax7.set_yscale('log')
#ax7.set_ylabel('$\Delta r [m]$')
ax7.set_title('Case iii')
# delta v
ax8.plot(time_days_3, v_diff_3)
ax8.set_yscale('log')
#ax8.set_ylabel('$\Delta v [m/s]$')
# delta a
ax9.plot(time_days_3, a_diff_3)
ax9.set_yscale('log')
#ax9.set_ylabel('$\Delta a [m/s^2]$')

for ax in fig.get_axes():
    ax.set_xlabel('Time [days]')
    #ax.set_xlim([min(time_days), max(time_days)])
    ax.grid()
plt.tight_layout()
plt.show()

################################################################
##### part B ###################################################
################################################################

from tudatpy.numerical_simulation import propagation_setup

forward_termination_settings = propagation_setup.propagator.time_termination(arrival_epoch_with_buffer)
backward_termination_settings = propagation_setup.propagator.time_termination(departure_epoch_with_buffer )

departure_epoch_2b = departure_epoch + time_of_flight/2

termination_settings_2b = propagation_setup.propagator.non_sequential_termination(forward_termination_settings, backward_termination_settings)

dynamics_simulator_2b = propagate_trajectory(departure_epoch_2b, termination_settings_2b, bodies, lambert_arc_ephemeris, use_perturbations = True)

# # Write results to file
# write_propagation_results_to_file(
#     dynamics_simulator, lambert_arc_ephemeris, "Q1",output_directory)

# Extract state history from dynamics simulator
state_history_2b = dynamics_simulator_2b.state_history

# Evaluate the Lambert arc model at each of the epochs in the state_history
lambert_history_2b = get_lambert_arc_history( lambert_arc_ephemeris, state_history_2b)

numerical_cartesian_elements_2b = result2array(state_history_2b)
lambert_cartesian_elements_2b = result2array(lambert_history_2b)

# for plotting
dependent_variables_2b = dynamics_simulator_2b.dependent_variable_history
# Extract time and Kepler elements from dependent variables
#kepler_elements = np.vstack(list(dependent_variables.values()))
time_2b = dependent_variables_2b.keys()
time_days_2b = [t / constants.JULIAN_DAY - departure_epoch_with_buffer / constants.JULIAN_DAY for t in time_2b]

### CALCULATE DELTA R
# x_pos_diff = numerical_cartesian_elements[:, 1] - lambert_cartesian_elements[:,1]
# y_pos_diff = numerical_cartesian_elements[:, 2] - lambert_cartesian_elements[:,2]
# z_pos_diff = (numerical_cartesian_elements[:, 3]) - lambert_cartesian_elements[:,3]
r_diff_2b = np.linalg.norm(numerical_cartesian_elements_2b[:,1:4]-lambert_cartesian_elements_2b[:,1:4], axis=1)

v_diff_2b = np.linalg.norm(numerical_cartesian_elements_2b[:,4:7]-lambert_cartesian_elements_2b[:,4:7], axis=1)

# getting acceleration
# acceleration from lambert
positions_sc_sun_2b = lambert_cartesian_elements_2b[:,1:4]
acceleration_comput_lambert_2b = np.empty(positions_sc_sun_2b.shape, dtype=np.float64)

acceleration_comput_norm_squared_2b = (np.linalg.norm(positions_sc_sun_2b, axis=1))**3
acceleration_comput_norm_squared_2b = acceleration_comput_norm_squared_2b.reshape(-1, 1)

mu_sun = bodies.get("Sun").gravitational_parameter
acceleration_comput_lambert_2b = (mu_sun/acceleration_comput_norm_squared_2b)*positions_sc_sun_2b
# acceleration from dependent variables
dependent_variables_in_array_2b = result2array(dependent_variables_2b)
a_diff_2b = np.linalg.norm(dependent_variables_in_array_2b[:,12:15]-acceleration_comput_lambert_2b[:], axis=1)

fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(9, 9))
#fig.suptitle('difference between numerical and lambert Cartesian elements
# delta r
ax1.plot(time_days_2b, r_diff_2b)
ax1.set_ylabel('$\Delta r [m]$')
ax1.set_title('Case ii,b')
ax1.set_yscale('log')
# delta v
ax2.plot(time_days_2b, v_diff_2b)
ax2.set_ylabel('$\Delta v [m/s]$')
ax2.set_yscale('log')
# delta a
ax3.plot(time_days_2b, a_diff_2b)
ax3.set_ylabel('$\Delta a [m/s^2]$')
ax3.set_yscale('log')

for ax in fig.get_axes():
    ax.set_xlabel('Time [days]')
    #ax.set_xlim([min(time_days), max(time_days)])
    ax.grid()
plt.tight_layout()
plt.show()