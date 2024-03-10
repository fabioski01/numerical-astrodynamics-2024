###########################################################################
#
# # Numerical Astrodynamics 2023/2024
#
# # Assignment 1 - Propagation Settings
#
###########################################################################

###########################################################################
# Question 2
# (30 points; Maximum text length: 20 lines) Use the following settings
# for the environment:
# • JUICE drag coefficient CD=1.2, reference area = 100 m2
# • JUICE radiation pressure coefficient Cr=1.2, reference area 100 m2
# • JUICE mass = 2 · 103 kg
# • Ganymede exponential atmosphere3 with ρ0 = 2 · 10−9 kg·m−3 and
# H = 40 km
# • Default settings for all other relevant bodies
# Define the following acceleration models acting on JUICE:
# • Spherical harmonic gravity of Ganymede, up to degree and order 2
# • Spherical harmonic gravity of Jupiter, up to degree 4 and order 0
# • Point mass gravity from Sun, Saturn, Europa, Io, and Callisto
# • Cannonball radiation pressure from the Sun, including shadowing by
# Ganymede
# • Aerodynamic force due to Ganymede’s exosphere
# Where necessary, extend the settings for the environment to allow these
# accelerations to be set up. Use the same integrator/propagator settings
# as in Q1.
# Propagate the orbit with the aforementioned dynamical model, saving the
# following list of dependent variables:
# • Keplerian elements of JUICE w.r.t. Ganymede
# • The gravitational acceleration vector due to Ganymede, Io, and the
# Sun, and the aerodynamic acceleration due to Ganymede
# • The aerodynamic and radiation pressure acceleration vectors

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
bodies_to_create = ['Ganymede', 'Jupiter', 'Sun', 'Saturn', 'Europa', 'Io', 'Callisto']  # input change # Define string names for bodies to be created from default.
# bodies_to_create = ['Ganymede']
global_frame_origin = 'Ganymede'
global_frame_orientation = 'ECLIPJ2000'
body_settings = environment_setup.get_default_body_settings(
    bodies_to_create, global_frame_origin, global_frame_orientation) # Create default body settings, usually from `spice`.

# Atmospheric model Ganymede # from slides #must be BEFORE creating body
density_scale_height = 40.0E3 # m
density_at_zero_altitude = 2.0E-9 # kg/m3
body_settings.get('Ganymede').atmosphere_settings = environment_setup.atmosphere.exponential(density_scale_height, density_at_zero_altitude)

# Create environment
bodies = environment_setup.create_system_of_bodies(body_settings) # Create system of selected celestial bodies



###########################################################################
# CREATE VEHICLE ##########################################################
###########################################################################

# Create vehicle object
bodies.create_empty_body('JUICE')

bodies.get("JUICE").mass = 2000 # i added this there was no mass. JUICE dry mass is 2480 kg, wet 6000kg. In slides uses 2000
#
# Create aerodynamic coefficient interface settings, and add to vehicle # # • Aerodynamic force due to Ganymede’s exosphere
reference_area = 100 # reference area 100 m2
drag_coefficient = 1.2
aero_coefficient_settings = environment_setup.aerodynamic_coefficients.constant(
    reference_area, [drag_coefficient, 0, 0]
)
environment_setup.add_aerodynamic_coefficient_interface(
    bodies, "JUICE", aero_coefficient_settings)


# Create radiation pressure settings, and add to vehicle # • Cannonball radiation pressure from the Sun, including shadowing by
# # Ganymede
reference_area_radiation = 100 # reference area 100 m2
radiation_pressure_coefficient = 1.2 # JUICE radiation pressure coefficient Cr=1.2,
occulting_bodies_dict = dict()
occulting_bodies_dict[ "Sun" ] = [ "Ganymede" ] # it might be occulting_bodies_dict = ["Ganymede"]
vehicle_target_settings = environment_setup.radiation_pressure.cannonball_radiation_target(
    reference_area_radiation, radiation_pressure_coefficient, occulting_bodies_dict )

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

# acceleration_settings_on_vehicle = dict(Ganymede=[propagation_setup.acceleration.point_mass_gravity()],)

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
                               propagation_setup.dependent_variable.single_acceleration(                               propagation_setup.acceleration.point_mass_gravity_type, "JUICE", "Sun"),
                               propagation_setup.dependent_variable.single_acceleration(propagation_setup.acceleration.point_mass_gravity_type, "JUICE", "Io"),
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
         filename='JUICEPropagationHistory_Q2.dat',
         directory='./'
         )

save2txt(solution=dependent_variables,
         filename='JUICEPropagationHistory_DependentVariables_Q2.dat',
         directory='./'
         )

###########################################################################
# PLOT RESULTS ############################################################
###########################################################################

# Extract time and Kepler elements from dependent variables
kepler_elements = np.vstack(list(dependent_variables.values()))
time = dependent_variables.keys()
time_days = [t / constants.JULIAN_DAY - simulation_start_epoch / constants.JULIAN_DAY for t in time]

# Extracting data acceelkòjsbefja
with open('JUICEPropagationHistory_DependentVariables_Q2.dat', 'r') as file:
    data = file.readlines()

n = len(data)
m = len(data[0].split())
array_keplelements_accelerations = np.zeros((n, m))
for i in range(n):
    array_keplelements_accelerations[i, :] = data[i].split()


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
ax1.plot(time_hours, semi_major_axis)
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
ax2.plot(time_hours, eccentricity)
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
ax3.plot(time_hours, inclination)
ax3.set_ylabel('Inclination [deg]')
# Argument of Periapsis
argument_of_periapsis = np.rad2deg(kepler_elements[:stoprange, 3])
ax4.plot(time_hours, argument_of_periapsis)
ax4.set_ylabel('Argument of Periapsis [deg]')
# Right Ascension of the Ascending Node
raan = np.rad2deg(kepler_elements[:stoprange, 4])
ax5.plot(time_hours, raan)
ax5.set_ylabel('RAAN [deg]')
# True Anomaly
true_anomaly = np.rad2deg(kepler_elements[:stoprange, 5])
ax6.scatter(time_hours, true_anomaly, s=1)
ax6.set_ylabel('True Anomaly [deg]')
ax6.set_yticks(np.arange(0, 361, step=60)) ###### default
#ax6.set_yticks(np.arange(90, 100, step=10))

for ax in fig.get_axes():
    ax.set_xlabel('Time [days]')
    ax.set_xlim([min(time_hours), max(time_hours)])
    ax.grid()
plt.tight_layout()
plt.show()

###########################################################################
# PART C.i ################################################################
###########################################################################
### PLOT ACC NORM OF SUN AND IO ON JUICE (GANYMEDE CENTERED)  #############
###########################################################################

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 12))
#fig.suptitle('Evolution of Kepler elements over the course of the propagation.')

# ACC SUN
acc_norm_of_sun_on_juice_in_gan_frame = np.linalg.norm(array_keplelements_accelerations[:, 7:10], axis=1)
ax1.plot(time_hours, acc_norm_of_sun_on_juice_in_gan_frame)
ax1.set_ylabel('Ganymede-centered gravitational acceleration by the Sun [m/s^2]')
ax1.set_title('Norms of the Ganymede-centered gravitational acceleration acting on JUICE, exerted by the Sun, over time')
####debugging
# plt.figure(figsize=(6, 4))
# plt.plot(time_hours, semi_major_axis)  # Assuming 'semi_major_axis' and 'time_hours' are correctly defined
# plt.xlabel('Time [hr]')
# plt.ylabel('Semi-major Axis [km]')
# plt.title('Semi-major Axis over Time')
# plt.grid(True)
# plt.show()

# acc IO
acc_norm_of_IO_on_juice_in_gan_frame = np.linalg.norm(array_keplelements_accelerations[:, 10:13], axis=1)
ax2.plot(time_hours, acc_norm_of_IO_on_juice_in_gan_frame)
ax2.set_ylabel('Ganymede-centered gravitational acceleration by Io [m/s^2]')
ax2.set_title('Norms of the Ganymede-centered gravitational acceleration acting on JUICE, exerted by Io, over time')
# ###debugging
# plt.figure(figsize=(6, 4))
# plt.plot(time_days, eccentricity)  # Assuming 'semi_major_axis' and 'time_hours' are correctly defined
# plt.xlabel('Time [days]')
# plt.ylabel('Eccentricity [-]')
# plt.title('Semi-major Axis over Time')
# plt.grid(True)
# plt.show()

# Inclination

for ax in fig.get_axes():
    ax.set_xlabel('Time [days]')
    ax.set_xlim([min(time_hours), max(time_hours)])
    ax.grid()
plt.tight_layout()
plt.show()

###########################################################################
# PART C.ii ###############################################################
###########################################################################
### ANALISI FOURIER-SESSUALE  #############################################
###########################################################################

# FFT Io
w = np.fft.fft(acc_norm_of_IO_on_juice_in_gan_frame)
freqs = np.fft.fftfreq(len(acc_norm_of_IO_on_juice_in_gan_frame), 10)
true_w = np.abs(w)[freqs > 0]
true_freq = freqs[freqs > 0]

flag = np.argmax(true_w)
period_fft = 1/true_freq[flag]/86400
print('period IO days')
print(period_fft)
print('period IO in hours')
print(period_fft*24)

# FFT Sun
w2 = np.fft.fft(acc_norm_of_sun_on_juice_in_gan_frame)
freqs2 = np.fft.fftfreq(len(acc_norm_of_sun_on_juice_in_gan_frame), 10)
true_w2 = np.abs(w2)[freqs2 > 0]
true_freq2 = freqs2[freqs2 > 0]

flag2 = np.argmax(true_w2)
period_fft2 = 1/true_freq2[flag2]/86400
print('period SUN days')
print(period_fft2)
print('period SUN hours')
print(period_fft2*24)

time_s = np.asarray([t for t in time])
time_s = time_s - time_s[0]
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9,9))
#fig.suptitle('Frequency of perturbation on Juice in Ganymede centered frame') #, size=18
ax1.loglog(true_freq2, true_w2/len(time_s))
ax1.set_ylabel('Acceleration Magnitude [m/s^2]') # , size=16
ax1.set_xlabel('Frequency [Hz]') # , size=16
# ax1.set_xlim([min(time_days), max(time_days)])
ax1.set_title('Frequency of perturbation of Ganymede-centered gravitational acceleration acting on JUICE, exerted by the Sun') # , size=16
ax1.grid()

ax2.loglog(true_freq, true_w/len(time_s))
ax2.set_ylabel('Acceleration Magnitude [m/s^2]') # , size=16
ax2.set_xlabel('Frequency [Hz]') # , size=16
# ax2.set_xlim([min(time_days), max(time_days)])
ax2.set_title('Frequency of perturbation of Ganymede-centered gravitational acceleration acting on JUICE, exerted by Io') # , size=16
ax2.grid()
plt.tight_layout()
plt.show()
# plt.savefig('JUICEPlot_freq.png')

###########################################################################
# PART C.iii ##############################################################
###########################################################################
### PERIODSSS OF JUICE  ###################################################
###########################################################################

mu_gany = bodies.get("Ganymede").gravitational_parameter
juice_period = 2*np.pi*np.sqrt((kepler_elements[0,0])**3/mu_gany)
print(str(juice_period) + ' in seconds')
print(str(juice_period/3600) + ' in hours')