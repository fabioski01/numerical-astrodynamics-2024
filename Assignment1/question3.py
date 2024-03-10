###########################################################################
#
# # Numerical Astrodynamics 2023/2024
#
# # Assignment 1 - Propagation Settings
#
###########################################################################

###########################################################################
# Question 3. (25 points; Maximum text length: 25 lines) For this question, you
# will re-use the results of the previous question, and run (in part c) a
# number of additional simulations. The focus of this question will be the
# influence of the direction of the acceleration vectors.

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
from scipy.constants import c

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
bodies_to_create = ['Ganymede', 'Jupiter', 'Sun', 'Saturn', 'Europa', 'Io',
                    'Callisto']  # input change # Define string names for bodies to be created from default.
# bodies_to_create = ['Ganymede']
global_frame_origin = 'Ganymede'
global_frame_orientation = 'ECLIPJ2000'
body_settings = environment_setup.get_default_body_settings(
    bodies_to_create, global_frame_origin,
    global_frame_orientation)  # Create default body settings, usually from `spice`.

# Atmospheric model Ganymede # from slides #must be BEFORE creating body
density_scale_height = 40.0E3  # m
density_at_zero_altitude = 2.0E-9  # kg/m3
body_settings.get('Ganymede').atmosphere_settings = environment_setup.atmosphere.exponential(density_scale_height,
                                                                                             density_at_zero_altitude)

# Create environment
bodies = environment_setup.create_system_of_bodies(body_settings)  # Create system of selected celestial bodies

###########################################################################
# CREATE VEHICLE ##########################################################
###########################################################################

# Create vehicle object
bodies.create_empty_body('JUICE')

bodies.get(
    "JUICE").mass = 2000  # i added this there was no mass. JUICE dry mass is 2480 kg, wet 6000kg. In slides uses 2000
#
# Create aerodynamic coefficient interface settings, and add to vehicle # # • Aerodynamic force due to Ganymede’s exosphere
reference_area = 100  # reference area 100 m2
drag_coefficient = 1.2
aero_coefficient_settings = environment_setup.aerodynamic_coefficients.constant(
    reference_area, [drag_coefficient, 0, 0]
)
environment_setup.add_aerodynamic_coefficient_interface(
    bodies, "JUICE", aero_coefficient_settings)

# Create radiation pressure settings, and add to vehicle # • Cannonball radiation pressure from the Sun, including shadowing by
# # Ganymede
reference_area_radiation = 100  # reference area 100 m2
radiation_pressure_coefficient = 1.2  # JUICE radiation pressure coefficient Cr=1.2,
occulting_bodies_dict = dict()
occulting_bodies_dict["Sun"] = ["Ganymede"]  # it might be occulting_bodies_dict = ["Ganymede"]
vehicle_target_settings = environment_setup.radiation_pressure.cannonball_radiation_target(
    reference_area_radiation, radiation_pressure_coefficient, occulting_bodies_dict)

environment_setup.add_radiation_pressure_target_model(
    bodies, "JUICE", vehicle_target_settings)

###########################################################################
# CREATE ACCELERATIONS ####################################################
###########################################################################

# Define bodies that are propagated, and their central bodies of propagation.
bodies_to_propagate = ['JUICE']
central_bodies = ['Ganymede']

# Define the following acceleration models acting on JUICE:
# • Spherical harmonic gravity of Ganymede, up to degree and order 2
# • Spherical harmonic gravity of Jupiter, up to degree 4 and order 0
# • Point mass gravity from Sun, Saturn, Europa, Io, and Callisto
# • Cannonball radiation pressure from the Sun, including shadowing by
# Ganymede
# • Aerodynamic force due to Ganymede’s exosphere


acceleration_settings_on_vehicle = dict(
    Ganymede=[propagation_setup.acceleration.spherical_harmonic_gravity(2, 2),
              propagation_setup.acceleration.aerodynamic()],
    Jupiter=[propagation_setup.acceleration.spherical_harmonic_gravity(4, 0)],
    Sun=[propagation_setup.acceleration.point_mass_gravity(),
         propagation_setup.acceleration.radiation_pressure()],
    Saturn=[propagation_setup.acceleration.point_mass_gravity()],
    Europa=[propagation_setup.acceleration.point_mass_gravity()],
    Io=[propagation_setup.acceleration.point_mass_gravity()],
    Callisto=[propagation_setup.acceleration.point_mass_gravity()],
)

acceleration_settings_on_vehicle_noaero = dict(
    Ganymede=[propagation_setup.acceleration.spherical_harmonic_gravity(2, 2)],
    Jupiter=[propagation_setup.acceleration.spherical_harmonic_gravity(4, 0)],
    Sun=[propagation_setup.acceleration.point_mass_gravity(),
         propagation_setup.acceleration.radiation_pressure()],
    Saturn=[propagation_setup.acceleration.point_mass_gravity()],
    Europa=[propagation_setup.acceleration.point_mass_gravity()],
    Io=[propagation_setup.acceleration.point_mass_gravity()],
    Callisto=[propagation_setup.acceleration.point_mass_gravity()],
)

acceleration_settings_on_vehicle_norad = dict(
    Ganymede=[propagation_setup.acceleration.spherical_harmonic_gravity(2, 2),
              propagation_setup.acceleration.aerodynamic()],
    Jupiter=[propagation_setup.acceleration.spherical_harmonic_gravity(4, 0)],
    Sun=[propagation_setup.acceleration.point_mass_gravity()],
    Saturn=[propagation_setup.acceleration.point_mass_gravity()],
    Europa=[propagation_setup.acceleration.point_mass_gravity()],
    Io=[propagation_setup.acceleration.point_mass_gravity()],
    Callisto=[propagation_setup.acceleration.point_mass_gravity()],
)

# acceleration_settings_on_vehicle = dict(Ganymede=[propagation_setup.acceleration.point_mass_gravity()],)

# Create global accelerations dictionary.
acceleration_settings = {'JUICE': acceleration_settings_on_vehicle}
acceleration_settings_noaero = {'JUICE': acceleration_settings_on_vehicle_noaero}
acceleration_settings_norad = {'JUICE': acceleration_settings_on_vehicle_norad}

# Create acceleration models.
acceleration_models = propagation_setup.create_acceleration_models(
    bodies, acceleration_settings, bodies_to_propagate, central_bodies)
acceleration_models_noaero = propagation_setup.create_acceleration_models(
    bodies, acceleration_settings_noaero, bodies_to_propagate, central_bodies)
acceleration_models_norad = propagation_setup.create_acceleration_models(
    bodies, acceleration_settings_norad, bodies_to_propagate, central_bodies)

###########################################################################
# CREATE PROPAGATION SETTINGS #############################################
###########################################################################

# Define initial state.
system_initial_state = spice.get_body_cartesian_state_at_epoch(
    target_body_name='JUICE',
    observer_body_name='Ganymede',
    reference_frame_name='ECLIPJ2000',
    aberration_corrections='NONE',
    ephemeris_time=simulation_start_epoch)

dependent_variables_to_save = [propagation_setup.dependent_variable.relative_position('JUICE', 'Sun'),
                               propagation_setup.dependent_variable.received_irradiance_shadow_function('JUICE', 'Sun'),

                               propagation_setup.dependent_variable.density('JUICE', 'Ganymede'),
                               propagation_setup.dependent_variable.body_fixed_airspeed_velocity('JUICE', 'Ganymede'),
                               propagation_setup.dependent_variable.inertial_to_body_fixed_rotation_frame('Ganymede'),
                               propagation_setup.dependent_variable.rsw_to_inertial_rotation_matrix('JUICE',
                                                                                                    'Ganymede'),

                               propagation_setup.dependent_variable.single_acceleration(
                                   propagation_setup.acceleration.cannonball_radiation_pressure_type, 'JUICE', 'Sun'
                               ),
                               propagation_setup.dependent_variable.single_acceleration(
                                   propagation_setup.acceleration.aerodynamic_type, 'JUICE', 'Ganymede'), ]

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

propagator_settings_noaero = propagation_setup.propagator.translational(
    central_bodies,
    acceleration_models_noaero,
    bodies_to_propagate,
    system_initial_state,
    simulation_start_epoch,
    integrator_settings,
    termination_settings,
    output_variables=[]
)

propagator_settings_norad = propagation_setup.propagator.translational(
    central_bodies,
    acceleration_models_norad,
    bodies_to_propagate,
    system_initial_state,
    simulation_start_epoch,
    integrator_settings,
    termination_settings,
    output_variables=[]
)

propagator_settings.print_settings.print_initial_and_final_conditions = True
propagator_settings_noaero.print_settings.print_initial_and_final_conditions = True
propagator_settings_norad.print_settings.print_initial_and_final_conditions = True

###########################################################################
# PROPAGATE ORBIT #########################################################
###########################################################################

# Create simulation object and propagate dynamics.
dynamics_simulator = numerical_simulation.create_dynamics_simulator(
    bodies, propagator_settings)
dynamics_simulator_noaero = numerical_simulation.create_dynamics_simulator(
    bodies, propagator_settings_noaero)
dynamics_simulator_norad = numerical_simulation.create_dynamics_simulator(
    bodies, propagator_settings_norad)

# Retrieve all data produced by simulation
propagation_results = dynamics_simulator.propagation_results
propagation_results_noaero = dynamics_simulator_noaero.propagation_results
propagation_results_norad = dynamics_simulator_norad.propagation_results

# Extract numerical solution for states and dependent variables
state_history = propagation_results.state_history
state_history_noaero = propagation_results_noaero.state_history
state_history_norad = propagation_results_norad.state_history

dependent_variables = propagation_results.dependent_variable_history
dependent_variables_noaero = propagation_results_noaero.dependent_variable_history
dependent_variables_norad = propagation_results_norad.dependent_variable_history

###########################################################################
# SAVE RESULTS ############################################################
###########################################################################

save2txt(solution=state_history,
         filename='JUICEPropagationHistory_Q3.dat',
         directory='./'
         )

save2txt(solution=dependent_variables,
         filename='JUICEPropagationHistory_DependentVariables_Q3.dat',
         directory='./'
         )

save2txt(solution=state_history_noaero,
         filename='JUICEPropagationHistory_Q3_noaero.dat',
         directory='./'
         )
#
# save2txt(solution=dependent_variables_noaero,
#          filename='JUICEPropagationHistory_DependentVariables_Q3_noaero.dat',
#          directory='./'
#          )

save2txt(solution=state_history_norad,
         filename='JUICEPropagationHistory_Q3_norad.dat',
         directory='./'
         )
#
# save2txt(solution=dependent_variables_norad,
#          filename='JUICEPropagationHistory_DependentVariables_Q3_norad.dat',
#          directory='./'
#          )


###########################################################################
# PART a AND b ############################################################
###########################################################################
# Manual computation of a_aero and a_SRP ##################################
###########################################################################

m = bodies.get('JUICE').mass
P = 3.828e+26  # PHOTON POWER OUTPUT LUMINOSITY
np_dep_var = np.vstack(list(dependent_variables.values()))
r_sun_satellite = np_dep_var[:, 0:3]
dist_sun_satellite = np.linalg.norm(r_sun_satellite, axis=1)

radiation_pressure_acceleration = (
        (P / (4 * np.pi * c)) * (radiation_pressure_coefficient * reference_area_radiation / m) * (
        r_sun_satellite / (dist_sun_satellite ** 3).reshape(-1, 1))
)
rho = np_dep_var[:, 4]
v_air_vec = np_dep_var[:, 5:8]
v_air = np.linalg.norm(v_air_vec, axis=1)
R_inert_body = np_dep_var[:, 8:17].reshape(-1, 3, 3)
aerodynamic_acceleration = np.empty(radiation_pressure_acceleration.shape)

for i in range(v_air.size):
    aerodynamic_acceleration[i, :] = -(rho[i] * v_air[i] * drag_coefficient * reference_area / (2 * m)) * (
            R_inert_body[i, :, :].transpose() @ v_air_vec[i, :])

########################################################################################
# COMPARISON BETWEEN PROPAGATED AND ANALYTICAL ACCELERATION. 3A ########################
########################################################################################
# Use these to manually compute the accelerations,and compare against the saved
# acceleration vectors. Use these results to generate a figure validating both
# the direction and magnitude of the radiation pressure and aerodynamic
# accelerations. Briefly explain if/why you think your results verify the implementation
########################################################################################

propagated_aerodyn_acceleration = np_dep_var[:, -3:]
propagated_rad_press_acceleration = np_dep_var[:, -6:-3]

time = dependent_variables.keys()
time_days = [t / constants.JULIAN_DAY - simulation_start_epoch / constants.JULIAN_DAY for t in time]

# plotting using SPHERICAL COORDINATESmodule and phase (instead of 3 components xyz)

fig, ((ax1, ax2, ax3), (ax4, ax5, ax6)) = plt.subplots(2, 3, figsize=(9, 9), sharey=False)
# aerodynamic difference module
ax1.plot(time_days, np.linalg.norm(propagated_aerodyn_acceleration - aerodynamic_acceleration, axis=1))
ax1.set_ylabel(r'$\Delta \mathbf{a}_{Aero}$ for numerical propagation and analytical'
               '\n propagation of aerodynamic acceleration')
ax1.set_title('Vector norm [$m/s^2$]')
# aerodynamic difference POLAR ANGLE = arccos(z/r)
ax2.plot(time_days, np.rad2deg(np.arccos((propagated_aerodyn_acceleration[:, 2] - aerodynamic_acceleration[:, 2]) / (
        np.linalg.norm(propagated_aerodyn_acceleration - aerodynamic_acceleration, axis=1) + 1e-9))))
ax2.set_title('Polar angle $\Theta$')
# aerodynamic difference AZIMUTH ANGLE = arctan(y/x)
ax3.plot(time_days, np.rad2deg(np.arctan2((propagated_aerodyn_acceleration[:, 1] - aerodynamic_acceleration[:, 1]),
                                          (propagated_aerodyn_acceleration[:, 0] - aerodynamic_acceleration[:, 0]))))
ax3.set_title('Azimuth angle $\Phi$')

# radiation pressure difference module
ax4.plot(time_days,
         np.linalg.norm(propagated_rad_press_acceleration[:, 0:3] - radiation_pressure_acceleration[:, 0:3], axis=1))
ax4.set_ylabel(r'$\Delta \mathbf{a}_{SRP}$ for numerical propagation and analytical'
               '\n propagation of radiation pressure acceleration')
# radiation pressure difference POLAR ANGLE = arccos(z/r)
ax5.plot(time_days,
         np.rad2deg(np.arccos((propagated_rad_press_acceleration[:, 2] - radiation_pressure_acceleration[:, 2]) / (
                 np.linalg.norm(propagated_aerodyn_acceleration - radiation_pressure_acceleration, axis=1) + 1e-9))))
# ax5.set_title('Polar angle $\Theta$')
# radiation pressure difference AZIMUTH ANGLE = arctan(y/x)
ax6.plot(time_days, np.rad2deg(
    np.arctan2((propagated_aerodyn_acceleration[:, 1] - radiation_pressure_acceleration[:, 1]),
               (propagated_aerodyn_acceleration[:, 0] - radiation_pressure_acceleration[:, 0]))))
# ax6.set_title('Azimuth angle $\Phi$')


for ax in fig.get_axes():
    ax.set_xlabel('Time [days]')
    ax.set_xlim([min(time_days), max(time_days)])
    ax.grid()
plt.tight_layout()
plt.show()

# plot in xyz cartesian

fig, ((ax1, ax2, ax3), (ax4, ax5, ax6)) = plt.subplots(2, 3, figsize=(9, 10), sharey=True, sharex=False)
# fig.suptitle('difference between numerical and analytical Cartesian elements
# x ACCELERATION DIFFERENCE AERODYNAMIC
ax1.plot(time_days, propagated_aerodyn_acceleration[:, 0] - aerodynamic_acceleration[:, 0])
ax1.set_ylabel(r'$\Delta \mathbf{a}_{Aero}$ for numerical propagation and analytical'
               '\n propagation of aerodynamic acceleration [$m/s^2$]')
ax1.set_title('x direction')
# y ACCELERATION DIFFERENCE AERODYNAMIC
ax2.plot(time_days, propagated_aerodyn_acceleration[:, 1] - aerodynamic_acceleration[:, 1])
# ax2.set_ylabel(r'$\|\Delta \mathbf{a}_{Aero,y}\|$ for numerical propagation and'
#                '\n analytical propagation of aerodynamic acceleration [m]')
ax2.set_title('y direction')
# z ACCELERATION DIFFERENCE AERODYNAMIC
ax3.plot(time_days, propagated_aerodyn_acceleration[:, 2] - aerodynamic_acceleration[:, 2])
# ax3.set_ylabel(r'$\|\Delta \mathbf{a}_{Aero,z}\|$ for numerical propagation and'
#                '\n analytical propagation of aerodynamic acceleration [m]')
ax3.set_title('z direction')
# x ACCELERATION DIFFERENCE RADIATION
ax4.plot(time_days, propagated_rad_press_acceleration[:, 0] - radiation_pressure_acceleration[:, 0])
ax4.set_ylabel(r'$\Delta \mathbf{a}_{SRP}$ for numerical propagation and analytical'
               '\n propagation of radiation pressure acceleration [$m/s^2$]')
# y ACCELERATION DIFFERENCE RADIATION
ax5.plot(time_days, propagated_rad_press_acceleration[:, 1] - radiation_pressure_acceleration[:, 1])
# ax5.set_ylabel(r'$\|\Delta \mathbf{a}_{Aero,y}\|$ for numerical propagation and'
#                '\n analytical propagation of radiation pressure acceleration [m]')
# z ACCELERATION DIFFERENCE RADIATION
ax6.plot(time_days, propagated_rad_press_acceleration[:, 2] - radiation_pressure_acceleration[:, 2])
# ax6.set_ylabel(r'$\|\Delta \mathbf{a}_{Aero,z}\|$ for numerical propagation and'
#                '\n analytical propagation of radiation pressure acceleration [m]')

for ax in fig.get_axes():
    ax.set_xlabel('Time [days]')
    ax.set_xlim([min(time_days), max(time_days)])
    ax.grid()
plt.tight_layout()
plt.show()

#########################################################################################
# RSW CONVERSION 3B #####################################################################
#########################################################################################
# Convert the aerodynamic acceleration, and the radiation pressure acceleration, to the
# RSW frame. Plot these three components of both accelerations as a function of time.
#########################################################################################

R_rsw_inert = np_dep_var[:, 17:26].reshape(-1, 3, 3)

rsw_aerodynamic_acceleration = np.empty(aerodynamic_acceleration.shape)
rsw_radiation_pressure_acceleration = np.empty(radiation_pressure_acceleration.shape)

for i in range(v_air.size):
    rsw_aerodynamic_acceleration[i, :] = R_rsw_inert[i, :, :].transpose() @ aerodynamic_acceleration[i, :]
    rsw_radiation_pressure_acceleration[i, :] = R_rsw_inert[i, :, :].transpose() @ radiation_pressure_acceleration[i, :]

fig, ((ax1, ax2, ax3), (ax4, ax5, ax6)) = plt.subplots(2, 3, figsize=(9, 10), sharey=False, sharex=False)
# fig.suptitle('difference between numerical and analytical Cartesian elements
# x ACCELERATION DIFFERENCE AERODYNAMIC
ax1.plot(time_days, rsw_aerodynamic_acceleration[:, 0])
ax1.set_ylabel(r'$\Delta \mathbf{a}_{Aero}$ for numerical propagation and analytical'
               '\n propagation of aerodynamic acceleration [$m/s^2$]')
ax1.set_title('R radial direction')
# y ACCELERATION DIFFERENCE AERODYNAMIC
ax2.plot(time_days, rsw_aerodynamic_acceleration[:, 1])
# ax2.set_ylabel(r'$\|\Delta \mathbf{a}_{Aero,y}\|$ for numerical propagation and'
#                '\n analytical propagation of aerodynamic acceleration [m]')
ax2.set_title('S along-track direction')
# z ACCELERATION DIFFERENCE AERODYNAMIC
ax3.plot(time_days, rsw_aerodynamic_acceleration[:, 2])
# ax3.set_ylabel(r'$\|\Delta \mathbf{a}_{Aero,z}\|$ for numerical propagation and'
#                '\n analytical propagation of aerodynamic acceleration [m]')
ax3.set_title('W across-track direction')
# x ACCELERATION DIFFERENCE RADIATION
ax4.plot(time_days, rsw_radiation_pressure_acceleration[:, 0])
ax4.set_ylabel(r'$\Delta \mathbf{a}_{SRP}$ for numerical propagation and analytical'
               '\n propagation of radiation pressure acceleration [$m/s^2$]')
# y ACCELERATION DIFFERENCE RADIATION
ax5.plot(time_days, rsw_radiation_pressure_acceleration[:, 1])
# ax5.set_ylabel(r'$\|\Delta \mathbf{a}_{Aero,y}\|$ for numerical propagation and'
#                '\n analytical propagation of radiation pressure acceleration [m]')
# z ACCELERATION DIFFERENCE RADIATION
ax6.plot(time_days, rsw_radiation_pressure_acceleration[:, 2])
# ax6.set_ylabel(r'$\|\Delta \mathbf{a}_{Aero,z}\|$ for numerical propagation and'
#                '\n analytical propagation of radiation pressure acceleration [m]')

for ax in fig.get_axes():
    ax.set_xlabel('Time [days]')
    ax.set_xlim([min(time_days), max(time_days)])
    ax.grid()
plt.tight_layout()
plt.show()

###########################################################################
# PART D.i ################################################################
###########################################################################
# Perform two additional propagations, turning off the aerodynamic
# acceleration in one, and turning off the radiation pressure in the
# other. (DONE PREVIOUSLY)
###########################################################################
# For both cases, plot the difference in three-dimensional positions
# ||ΔrG,s(t)|| w.r.t. the nominal propagation.
###########################################################################

# Extract time and Kepler elements from dependent variables
kepler_elements = np.vstack(list(dependent_variables.values()))
time = dependent_variables.keys()
time_days = [t / constants.JULIAN_DAY - simulation_start_epoch / constants.JULIAN_DAY for t in time]

numerical_cartesian_elements = result2array(state_history)
numerical_cartesian_elements_noaero = result2array(state_history_noaero)
numerical_cartesian_elements_norad = result2array(state_history_norad)

r_nominal = numerical_cartesian_elements[:, 1:4]
r_noaero = numerical_cartesian_elements_noaero[:, 1:4]
r_norad = numerical_cartesian_elements_norad[:, 1:4]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 5), sharey=False)
# fig.suptitle('difference between numerical and analytical Cartesian elements
# x position
r_diff_nom_noaero = np.linalg.norm(r_nominal - r_noaero, axis=1)
ax1.plot(time_days, r_diff_nom_noaero)
ax1.set_ylabel(r'$\|\Delta \mathbf{r}_{G,s}(t)\|$ for nominal propagation and'
               '\n propagation without aerodynamic acceleration [m]')
# y  position
r_diff_nom_norad = np.linalg.norm(r_nominal - r_norad, axis=1)
ax2.plot(time_days, r_diff_nom_norad)
ax2.set_ylabel(r'$\|\Delta \mathbf{r}_{G,s}(t)\|$ for nominal propagation and propagation'
               '\n without radiation pressure acceleration [m]')

for ax in fig.get_axes():
    ax.set_xlabel('Time [days]')
    ax.set_xlim([min(time_days), max(time_days)])
    ax.grid()
plt.tight_layout()
plt.show()
