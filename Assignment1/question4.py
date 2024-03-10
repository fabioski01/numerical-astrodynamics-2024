###########################################################################
#
# # Numerical Astrodynamics 2023/2024
#
# # Assignment 1 - Propagation Settings
#
###########################################################################

###########################################################################
# Question 4
# 4. (30 points; Maximum text length: 20 lines) Now change the center
# of propagation to Jupiter, and rerun the simulation once with the dynamical
# model of question 1, and once with that of question 2.
# -
# You now have the following four sets of results that you can compare:
# i Unperturbed, Ganymede-centered propagation (from question 1).
# ii Unperturbed, Jupiter-centered propagation (from this question).
# iii Perturbed, Ganymede-centered propagation (from question 2).
# iv Perturbed, Jupiter-centered propagation (from this question).
# Note: When changing the entry in central bodies of the propagation to
# Jupiter, also change the global frame origin to Jupiter, while leaving
# the global frame orientation unchanged.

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
global_frame_origin = 'Jupiter'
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
central_bodies = ['Jupiter']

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

acceleration_settings_on_vehicle_unpert = dict(Ganymede=[propagation_setup.acceleration.point_mass_gravity()],)

# Create global accelerations dictionary.
acceleration_settings = {'JUICE': acceleration_settings_on_vehicle}
acceleration_settings_unpert = {'JUICE': acceleration_settings_on_vehicle_unpert}

# Create acceleration models.
acceleration_models = propagation_setup.create_acceleration_models(
    bodies, acceleration_settings, bodies_to_propagate, central_bodies)
acceleration_models_unpert = propagation_setup.create_acceleration_models(
    bodies, acceleration_settings_unpert, bodies_to_propagate, central_bodies)



###########################################################################
# CREATE PROPAGATION SETTINGS #############################################
###########################################################################

# Define initial state.
system_initial_state = spice.get_body_cartesian_state_at_epoch(
    target_body_name='JUICE',
    observer_body_name='Jupiter',
    reference_frame_name='ECLIPJ2000',
    aberration_corrections='NONE',
    ephemeris_time=simulation_start_epoch
)

# Define required outputs # in single norm, point mass for sun and jupiter, harmonic for ganym
dependent_variables_to_save = [#propagation_setup.dependent_variable.total_acceleration("JUICE"),
                               # propagation_setup.dependent_variable.keplerian_state("JUICE", "Ganymede"),
                               # propagation_setup.dependent_variable.latitude("JUICE", "Ganymede"),
                               # propagation_setup.dependent_variable.longitude("JUICE", "Ganymede"),
                               # propagation_setup.dependent_variable.single_acceleration(propagation_setup.acceleration.point_mass_gravity_type, "JUICE", "Sun"),
                               # propagation_setup.dependent_variable.single_acceleration(propagation_setup.acceleration.point_mass_gravity_type, "JUICE", "Io"),
                               propagation_setup.dependent_variable.relative_position('Ganymede', 'Jupiter'),
                               propagation_setup.dependent_variable.relative_velocity('Ganymede', 'Jupiter'),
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

propagator_settings_unpert = propagation_setup.propagator.translational(
    central_bodies,
    acceleration_models_unpert,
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
dynamics_simulator_unpert = numerical_simulation.create_dynamics_simulator(
    bodies, propagator_settings_unpert)

# Retrieve all data produced by simulation
propagation_results = dynamics_simulator.propagation_results
propagation_results_unpert = dynamics_simulator_unpert.propagation_results


# Extract numerical solution for states and dependent variables
state_history = propagation_results.state_history
state_history_unpert = propagation_results_unpert.state_history

dependent_variables = propagation_results.dependent_variable_history
dependent_variables_unpert = propagation_results_unpert.dependent_variable_history

###########################################################################
# SAVE RESULTS ############################################################
###########################################################################

save2txt(solution=state_history,
         filename='JUICEPropagationHistory_Q4_iv.dat',
         directory='./'
         )

save2txt(solution=dependent_variables,
         filename='JUICEPropagationHistory_DependentVariables_Q4_iv.dat',
         directory='./'
         )

save2txt(solution=state_history_unpert,
         filename='JUICEPropagationHistory_Q4_ii.dat',
         directory='./'
         )

save2txt(solution=dependent_variables_unpert,
         filename='JUICEPropagationHistory_DependentVariables_Q4_ii.dat',
         directory='./'
         )

#############################################################################
### PLOTTING |Δr_G,s(t)| BETWEEN JUPITER- AND GANYMEDE-CENTERED PROPAGATIONS
#############################################################################
# Plot the difference in total position ||Δr_G,s(t)||, as a function of time, between
# (i) and (ii), and between (iii) and (iv). These will be denoted as
# ||Δr(t)||i,ii and ||Δr(t)||iii,iv, respectively.
# Note that, in cases (ii) and (iv) (JUPITER-CENTERED PROPS)
# the propagated state that is saved will be xJ,s, not xG,s. For cases (ii)
# and (iv), save xG,J as dependent variable to compute xG,s for these cases.
#############################################################################

###### PERTURBATED iii-iv
numerical_cartesian_jupiter_perturbated = result2array(state_history)
with open('JUICEPropagationHistory_DependentVariables_Q4_iv.dat', 'r') as file:
    dependent_variables_Q4_iv_data = file.readlines()
# solving that it opens the dat as list and not as array
n = len(dependent_variables_Q4_iv_data)
m = len(dependent_variables_Q4_iv_data[0].split())
dependent_variables_Q4_iv = np.zeros((n, m))
for i in range(n):
    dependent_variables_Q4_iv[i, :] = dependent_variables_Q4_iv_data[i].split()

# gettin r_G,s (WE HAD r_J,s!!!)
numerical_cartesian_jupiter_perturbated_Gs = numerical_cartesian_jupiter_perturbated[:,
                                             1:4] - dependent_variables_Q4_iv[:, 1:4]

with open('JUICEPropagationHistory_Q2.dat', 'r') as file:
    numerical_cartesian_ganymede_perturbated_data = file.readlines()
# solving that it opens the dat as list and not as array
n = len(numerical_cartesian_ganymede_perturbated_data)
m = len(numerical_cartesian_ganymede_perturbated_data[0].split())
numerical_cartesian_ganymede_perturbated = np.zeros((n, m))
for i in range(n):
    numerical_cartesian_ganymede_perturbated[i, :] = numerical_cartesian_ganymede_perturbated_data[i].split()

delta_position_G_s_perturbated = np.linalg.norm(
    numerical_cartesian_jupiter_perturbated_Gs[:, 0:3] - numerical_cartesian_ganymede_perturbated[:, 1:4], axis=1)

###### UN-PERTURBATED i-ii
numerical_cartesian_jupiter_NONperturbated = result2array(state_history_unpert)
with open('JUICEPropagationHistory_DependentVariables_Q4_ii.dat', 'r') as file:
    dependent_variables_Q4_ii_data = file.readlines()
# solving that it opens the dat as list and not as array
n = len(dependent_variables_Q4_ii_data)
m = len(dependent_variables_Q4_ii_data[0].split())
dependent_variables_Q4_ii = np.zeros((n, m))
for i in range(n):
    dependent_variables_Q4_ii[i, :] = dependent_variables_Q4_ii_data[i].split()

# gettin r_G,s (WE HAD r_J,s!!!)
numerical_cartesian_jupiter_NONperturbated_Gs = numerical_cartesian_jupiter_NONperturbated[:,
                                                1:4] - dependent_variables_Q4_ii[:, 1:4]

with open('JUICEPropagationHistory_Q1.dat', 'r') as file:
    numerical_cartesian_ganymede_NONperturbated_data = file.readlines()
# solving that it opens the dat as list and not as array
n = len(numerical_cartesian_ganymede_NONperturbated_data)
m = len(numerical_cartesian_ganymede_NONperturbated_data[0].split())
numerical_cartesian_ganymede_NONperturbated = np.zeros((n, m))
for i in range(n):
    numerical_cartesian_ganymede_NONperturbated[i, :] = numerical_cartesian_ganymede_NONperturbated_data[i].split()

delta_position_G_s_NONperturbated = np.linalg.norm(
    numerical_cartesian_jupiter_NONperturbated_Gs[:, 0:3] - numerical_cartesian_ganymede_NONperturbated[:, 1:4], axis=1)



# Extract time and Kepler elements from dependent variables
# kepler_elements = np.vstack(list(dependent_variables.values()))
time = dependent_variables.keys()
time_days = [t / constants.JULIAN_DAY - simulation_start_epoch / constants.JULIAN_DAY for t in time]


fig, ((ax1, ax2)) = plt.subplots(1, 2, figsize=(9, 5))
#fig.suptitle('Evolution of Kepler elements over the course of the propagation.')

# ||Δr(t)||iii,iv
ax2.plot(time_days, delta_position_G_s_perturbated)
ax2.set_ylabel('$\|\Delta r_{G,s}(t)\|_{iii,iv}$')
ax2.set_title('Case iii-iv (with perturbations)')
####debugging
# plt.figure(figsize=(6, 4))
# plt.plot(time_days, delta_position_G_s_jupiter_perturbated)  # Assuming 'semi_major_axis' and 'time_hours' are correctly defined
# plt.xlabel('Time [days]')
# plt.ylabel('$\|\delta r_{G,s}(t)\|')
# plt.title('title here')
# plt.grid(True)
# plt.show()

# Eccentricity
ax1.plot(time_days, delta_position_G_s_NONperturbated)
ax1.set_ylabel('$\|\Delta r_{G,s}(t)\|_{i,ii}$')
ax1.set_title('Case i-ii (without perturbations)')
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
    ax.set_xlim([min(time_days), max(time_days)])
    ax.grid()
plt.tight_layout()
plt.show()



#############################################################################
### GETTING CARTESIAN DATA GANYMEDE-JUICE FROM
### THE DATA JUPITER-JUICE
#############################################################################
# Add to results extract file: row 5: Final propagation time and Cartesian
# state (case ii, as JUICE’s Ganymede-centered Cartesian state).
# Add to results extract file: row 6: Final propagation time and Cartesian
# state (case iv, as JUICE’s Ganymede-centered Cartesian state)
#############################################################################
# Since the propagation output of this case is in a Jupiter-centered frame,
# you will need to perform a frame translation
#############################################################################


# gettin r_G,s (WE HAD r_J,s!!!) CASE ii
numerical_cartesian_jupiter_NONperturbated_Gs_withvel = numerical_cartesian_jupiter_NONperturbated - dependent_variables_Q4_ii
# gettin r_G,s (WE HAD r_J,s!!!) CASE iv
numerical_cartesian_jupiter_perturbated_Gs_withvel = numerical_cartesian_jupiter_perturbated - dependent_variables_Q4_iv



#############################################################################
### FFT for part C
#############################################################################
# (c) Using the expressions you formulated earlier (make explicit references
# to your equations), deduce the primary physical and mathematical
# reason(s) for the difference between ||Δr(t)||i,ii and ||Δr(t)||iii,iv, and
# form a hypothesis for the reason that ||Δr(t)||i,ii ≫ ||Δr(t)||iii,iv
#############################################################################

# FFT $\|\delta r_{G,s}(t)\|_{iii,iv}$
w = np.fft.fft(delta_position_G_s_perturbated)
freqs = np.fft.fftfreq(len(delta_position_G_s_perturbated), 10)
true_w = np.abs(w)[freqs > 0]
true_freq = freqs[freqs > 0]

flag = np.argmax(true_w)
period_fft = 1/true_freq[flag]/86400
print('period $\|\delta r_{G,s}(t)\|_{iii,iv}$ days')
print(period_fft)
print('period $\|\delta r_{G,s}(t)\|_{iii,iv}$ in hours')
print(period_fft*24)

# FFT $\|\delta r_{G,s}(t)\|_{i,iii}$
w2 = np.fft.fft(delta_position_G_s_NONperturbated)
freqs2 = np.fft.fftfreq(len(delta_position_G_s_NONperturbated), 10)
true_w2 = np.abs(w2)[freqs2 > 0]
true_freq2 = freqs2[freqs2 > 0]

flag2 = np.argmax(true_w2)
period_fft2 = 1/true_freq2[flag2]/86400
print('period $\|\delta r_{G,s}(t)\|_{i,ii}$ days')
print(period_fft2)
print('period $\|\delta r_{G,s}(t)\|_{i,ii}$ hours')
print(period_fft2*24)

time_s = np.asarray([t for t in time])
time_s = time_s - time_s[0]
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9,9))
#fig.suptitle('Frequency of perturbation on Juice in Ganymede centered frame') #, size=18
ax1.loglog(true_freq, true_w2/len(time_s))
ax1.set_ylabel('Position Magnitude [m]') # , size=16
ax1.set_xlabel('Frequency [Hz]') # , size=16
# ax1.set_xlim([min(time_days), max(time_days)])
ax1.set_title('Frequency of perturbation of position difference on JUICE, PERTURBATED propagation') # , size=16
ax1.grid()

ax2.loglog(true_freq2, true_w/len(time_s))
ax2.set_ylabel('Position Magnitude [m]') # , size=16
ax2.set_xlabel('Frequency [Hz]') # , size=16
# ax2.set_xlim([min(time_days), max(time_days)])
ax2.set_title('Frequency of perturbation of position difference on JUICE, NON-PERTURBATED propagation') # , size=16
ax2.grid()
plt.tight_layout()
plt.show()
# plt.savefig('JUICEPlot_freq.png')