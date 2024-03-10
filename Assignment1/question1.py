###########################################################################
#
# # Numerical Astrodynamics 2023/2024
#
# # Assignment 1 - Propagation Settings
#
###########################################################################


"""
Copyright (c) 2010-2020, Delft University of Technology
All rights reserved

This file is part of Tudat. Redistribution and use in source and
binary forms, with or without modification, are permitted exclusively
under the terms of the Modified BSD license. You should have received
a copy of the license with this file. If not, please or visit:
http://tudat.tudelft.nl/LICENSE.
"""

import os

import numpy as np
from matplotlib import pyplot as plt

from tudatpy.data import save2txt
from tudatpy import constants
from tudatpy.interface import spice
from tudatpy import numerical_simulation
from tudatpy.numerical_simulation import environment_setup
from tudatpy.numerical_simulation import propagation_setup
from tudatpy import astro

# Retrieve current directory
from tudatpy.util import result2array

current_directory = os.getcwd()

# # student number: 1244779 --> 1244ABC -->Fabio Meloni 5943183
A = 1
B = 8
C = 3

simulation_start_epoch = 35.4 * constants.JULIAN_YEAR + A * 7.0 * constants.JULIAN_DAY + B * constants.JULIAN_DAY + C * constants.JULIAN_DAY / 24.0
simulation_end_epoch = simulation_start_epoch + 344.0 * constants.JULIAN_DAY / 24.0


###########################################################################
# CREATE ENVIRONMENT ######################################################
###########################################################################

# Load spice kernels.
spice.load_standard_kernels()
spice.load_kernel("./juice_mat_crema_5_1_150lb_v01.bsp");  # input directory

# Create settings for celestial bodies
# bodies_to_create = ['Ganymede', 'Jupiter', 'Sun']  # input change # Define string names for bodies to be created from default.
bodies_to_create = ['Ganymede']
global_frame_origin = 'Ganymede'
global_frame_orientation = 'ECLIPJ2000'
body_settings = environment_setup.get_default_body_settings(
    bodies_to_create, global_frame_origin, global_frame_orientation) # Create default body settings, usually from `spice`.

# Create environment
bodies = environment_setup.create_system_of_bodies(body_settings) # Create system of selected celestial bodies


###########################################################################
# CREATE VEHICLE ##########################################################
###########################################################################

# Create vehicle object
bodies.create_empty_body('JUICE')


###########################################################################
# CREATE ACCELERATIONS ####################################################
###########################################################################

# Define bodies that are propagated, and their central bodies of propagation.
bodies_to_propagate = ['JUICE']
central_bodies = ['Ganymede']

acceleration_settings_on_vehicle = dict(Ganymede=[propagation_setup.acceleration.point_mass_gravity()],)

# Create global accelerations dictionary.
acceleration_settings = {'JUICE': acceleration_settings_on_vehicle}

# Create acceleration models.
acceleration_models = propagation_setup.create_acceleration_models(
    bodies, acceleration_settings, bodies_to_propagate, central_bodies)


###########################################################################
# CREATE PROPAGATION SETTINGS #############################################
###########################################################################

# Define initial state.
system_initial_state = spice.get_body_cartesian_state_at_epoch(
    target_body_name='JUICE',
    observer_body_name='Ganymede',
    reference_frame_name='ECLIPJ2000',
    aberration_corrections='NONE',
    ephemeris_time=simulation_start_epoch
)

# Define required outputs # in single norm, point mass for sun and jupiter, harmonic for ganym
dependent_variables_to_save = [#propagation_setup.dependent_variable.total_acceleration("JUICE"),
                               propagation_setup.dependent_variable.keplerian_state("JUICE", "Ganymede"),
                               # propagation_setup.dependent_variable.latitude("JUICE", "Ganymede"),
                               # propagation_setup.dependent_variable.longitude("JUICE", "Ganymede"),
                               # propagation_setup.dependent_variable.single_acceleration_norm(
                               #     propagation_setup.acceleration.point_mass_gravity_type, "JUICE", "Sun"),
                               # propagation_setup.dependent_variable.single_acceleration_norm(
                               #     propagation_setup.acceleration.point_mass_gravity_type, "JUICE", "Jupiter"),
                               # propagation_setup.dependent_variable.single_acceleration_norm(
                               #     propagation_setup.acceleration.spherical_harmonic_gravity_type, "JUICE", "Ganymede"),
                               # propagation_setup.dependent_variable.single_acceleration_norm(
                               #     propagation_setup.acceleration.point_mass_gravity_type, "JUICE", "Ganymede"),
                               ]

# Create numerical integrator settings.
fixed_step_size = 10.0  # step size 10 seconds
integrator_settings = propagation_setup.integrator.runge_kutta_4(fixed_step_size)

# Create propagation settings.
termination_settings = propagation_setup.propagator.time_termination(simulation_end_epoch)
propagator_settings = propagation_setup.propagator.translational(
    central_bodies,
    acceleration_models,
    bodies_to_propagate,
    system_initial_state,
    simulation_start_epoch,
    integrator_settings,
    termination_settings,
    output_variables=dependent_variables_to_save
)

propagator_settings.print_settings.print_initial_and_final_conditions = True

###########################################################################
# PROPAGATE ORBIT #########################################################
###########################################################################

# Create simulation object and propagate dynamics.
dynamics_simulator = numerical_simulation.create_dynamics_simulator(
    bodies, propagator_settings)

# Retrieve all data produced by simulation
propagation_results = dynamics_simulator.propagation_results

# Extract numerical solution for states and dependent variables
state_history = propagation_results.state_history
dependent_variables = propagation_results.dependent_variable_history

###########################################################################
# SAVE RESULTS ############################################################
###########################################################################

save2txt(solution=state_history,
         filename='JUICEPropagationHistory_Q1.dat',
         directory='./'
         )

save2txt(solution=dependent_variables,
         filename='JUICEPropagationHistory_DependentVariables_Q1.dat',
         directory='./'
         )


###########################################################################
# PLOT RESULTS ############################################################
###########################################################################

# Extract time and Kepler elements from dependent variables
kepler_elements = np.vstack(list(dependent_variables.values()))
time = dependent_variables.keys()
time_days = [t / constants.JULIAN_DAY - simulation_start_epoch / constants.JULIAN_DAY for t in time]

# debugging
# print(time_days)

# from guide#####

# time_hours = dep_vars_array[:,0]/3600
# time_hours = [t * 24 for t in time_days]  # Convert days to hours directly  #fix this shit
# time_hours = time_days # i dont want to change all the calls
# full range is 344 hours, around 14 days
stoppoint = len(time_days) // 1
stoprange = stoppoint #stoprange to reduce time range
# debuggg
# print(midpoint)
# print(len(time_days))
# print(time_days[61920])
time_hours = time_days[:stoprange]  # time in weeks lol
# Plot Kepler elements as a function of time
# kepler_elements = dep_vars_array[:,4:10]
fig, ((ax1, ax2), (ax3, ax4), (ax5, ax6)) = plt.subplots(3, 2, figsize=(9, 12))
#fig.suptitle('Evolution of Kepler elements over the course of the propagation.')

# Semi-major Axis
semi_major_axis = kepler_elements[:stoprange, 0] / 1e3
ax1.plot(time_hours, semi_major_axis-kepler_elements[0,0])
ax1.set_ylabel('Semi-major axis [km]')
####debugging
# plt.figure(figsize=(6, 4))
# plt.plot(time_hours, semi_major_axis)  # Assuming 'semi_major_axis' and 'time_hours' are correctly defined
# plt.xlabel('Time [hr]')
# plt.ylabel('Semi-major Axis [km]')
# plt.title('Semi-major Axis over Time')
# plt.grid(True)
# plt.show()

# Eccentricity
eccentricity = kepler_elements[:stoprange, 1]
ax2.plot(time_hours, eccentricity-kepler_elements[0,1])
ax2.set_ylabel('Eccentricity [-]')
# ###debugging
# plt.figure(figsize=(6, 4))
# plt.plot(time_days, eccentricity)  # Assuming 'semi_major_axis' and 'time_hours' are correctly defined
# plt.xlabel('Time [days]')
# plt.ylabel('Eccentricity [-]')
# plt.title('Semi-major Axis over Time')
# plt.grid(True)
# plt.show()

# Inclination
inclination = np.rad2deg(kepler_elements[:stoprange, 2])
ax3.plot(time_hours, inclination - np.rad2deg(kepler_elements[0,2]))
ax3.set_ylabel('Inclination [deg]')
# Argument of Periapsis
argument_of_periapsis = np.rad2deg(kepler_elements[:stoprange, 3])
ax4.plot(time_hours, argument_of_periapsis - np.rad2deg(kepler_elements[0,3]))
ax4.set_ylabel('Argument of Periapsis [deg]')
# Right Ascension of the Ascending Node
raan = np.rad2deg(kepler_elements[:stoprange, 4])
ax5.plot(time_hours, raan- np.rad2deg(kepler_elements[0,4]))
ax5.set_ylabel('RAAN [deg]')
# True Anomaly
true_anomaly = np.rad2deg(kepler_elements[:stoprange, 5])
ax6.scatter(time_hours, (true_anomaly- np.rad2deg(kepler_elements[0,5])), s=1)
ax6.set_ylabel('True Anomaly [deg]')
#ax6.set_yticks(np.arange(0, 361, step=60)) ###### default

for ax in fig.get_axes():
    ax.set_xlabel('Time [days]')
    ax.set_xlim([min(time_hours), max(time_hours)])
    ax.grid()
plt.tight_layout()
plt.show()

#######################################################################################################################
############################################# PART 1.D ################################################################
# Based on this analytical solution, quantify the error of the numerical integration procedure, in both Keplerian
# and Cartesian elements, by creating figures of the difference between the numerical result and the analytical solution
#######################################################################################################################

gravit_param_ganym = bodies.get("Ganymede").gravitational_parameter  # porcodido
analytical_elements = np.empty(kepler_elements.shape, dtype=np.float64)  # preallocate tab   le analytical keplerian
analytical_elements_cartesian = np.empty(kepler_elements.shape, dtype=np.float64)  # preallocate anal cartesiannn

dt = fixed_step_size
t_initial_loop = 0
i = 0
while t_initial_loop <= simulation_end_epoch - simulation_start_epoch:
    analytical_elements[i, :] = np.transpose(
        astro.two_body_dynamics.propagate_kepler_orbit(kepler_elements[0, :], t_initial_loop, gravit_param_ganym))
    analytical_elements_cartesian[i, :] = np.transpose(
        astro.element_conversion.keplerian_to_cartesian(analytical_elements[i, :], gravit_param_ganym))
    i += 1
    t_initial_loop += dt

numerical_cartesian_elements = result2array(state_history)


fig, ((ax1, ax2), (ax3, ax4), (ax5, ax6)) = plt.subplots(3, 2, figsize=(9, 12))
#fig.suptitle('difference between numerical and analytical Kepler elements
# Semi-major Axis
semi_major_axis_diff = (kepler_elements[:, 0]  - analytical_elements[:,0])/ 1e3
ax1.plot(time_hours, semi_major_axis_diff)
ax1.set_ylabel('Semi-major axis [km]')
####debugging
# plt.figure(figsize=(6, 4))
# plt.plot(time_hours, semi_major_axis)  # Assuming 'semi_major_axis' and 'time_hours' are correctly defined
# plt.xlabel('Time [hr]')
# plt.ylabel('Semi-major Axis [km]')
# plt.title('Semi-major Axis over Time')
# plt.grid(True)
# plt.show()

# Eccentricity
eccentricity_diff = kepler_elements[:, 1] - analytical_elements[:,1]
ax2.plot(time_hours, eccentricity_diff)
ax2.set_ylabel('Eccentricity [-]')
# ###debugging
# plt.figure(figsize=(6, 4))
# plt.plot(time_days, eccentricity)  # Assuming 'semi_major_axis' and 'time_hours' are correctly defined
# plt.xlabel('Time [days]')
# plt.ylabel('Eccentricity [-]')
# plt.title('Semi-major Axis over Time')
# plt.grid(True)
# plt.show()

# Inclination
inclination_diff = np.rad2deg((kepler_elements[:, 2])-analytical_elements[:,2])
ax3.plot(time_hours, inclination_diff)
ax3.set_ylabel('Inclination [deg]')
# Argument of Periapsis
argument_of_periapsis_diff = np.rad2deg(kepler_elements[:, 3]-analytical_elements[:,3])
ax4.plot(time_hours, argument_of_periapsis_diff)
ax4.set_ylabel('Argument of Periapsis [deg]')

# Right Ascension of the Ascending Node
raan_diff = np.rad2deg(kepler_elements[:, 4]-analytical_elements[:,4])
ax5.plot(time_hours, raan_diff)
ax5.set_ylabel('RAAN [deg]')

# True Anomaly
true_anomaly_diff = np.rad2deg(np.unwrap(kepler_elements[:, 5]) - np.unwrap(analytical_elements[:,5]))
#ax6.scatter(time_hours, true_anomaly, s=1)
ax6.plot(time_hours, true_anomaly_diff)
ax6.set_ylabel('True Anomaly [deg]')
#ax6.set_yticks(np.arange(0, 361, step=60)) ###### default
#ax6.set_yticks(np.arange(90, 100, step=10))

for ax in fig.get_axes():
    ax.set_xlabel('Time [days]')
    ax.set_xlim([min(time_hours), max(time_hours)])
    ax.grid()
plt.tight_layout()
plt.show()


fig, ((ax1, ax4), (ax2, ax5), (ax3, ax6)) = plt.subplots(3, 2, figsize=(9, 12))
#fig.suptitle('difference between numerical and analytical Cartesian elements
# x position
x_pos_diff = numerical_cartesian_elements[:, 1]  - analytical_elements_cartesian[:,0]
ax1.plot(time_hours, x_pos_diff)
ax1.set_ylabel('x direction')
ax1.set_title('Position difference [m]')
# y  position
y_pos_diff = numerical_cartesian_elements[:, 2] - analytical_elements_cartesian[:,1]
ax2.plot(time_hours, y_pos_diff)
ax2.set_ylabel('y direction [m]')
# z  position
z_pos_diff = (numerical_cartesian_elements[:, 3])- analytical_elements_cartesian[:,2]
ax3.plot(time_hours, z_pos_diff)
ax3.set_ylabel('z direction [m]')
# x velocity
x_vel_diff = numerical_cartesian_elements[:, 4]-analytical_elements_cartesian[:,3]
ax4.plot(time_hours, x_vel_diff)
ax4.set_title('Velocity difference [m]')
# ax4.set_ylabel('x_vel_diff [m/s]')
# y velocity
y_vel_diff = numerical_cartesian_elements[:, 5]-analytical_elements_cartesian[:,4]
ax5.plot(time_hours, y_vel_diff)
# ax5.set_ylabel('y_vel_diff [m/s]')
# z  velocity
z_vel_diff = numerical_cartesian_elements[:, 6] -analytical_elements_cartesian[:,5]
ax6.plot(time_hours, z_vel_diff)
# ax6.set_ylabel('z_vel_diff [m/s')

for ax in fig.get_axes():
    ax.set_xlabel('Time [days]')
    ax.set_xlim([min(time_hours), max(time_hours)])
    ax.grid()
plt.tight_layout()
plt.show()