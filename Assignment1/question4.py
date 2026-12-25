# Same orbits as questions 1 and 2, propagated around Jupiter instead of Ganymede.
# Run question1.py and question2.py first: this script reads their output.

"""
Copyright (c) 2010-2020, Delft University of Technology
All rights reserved

This file is part of Tudat. Redistribution and use in source and
binary forms, with or without modification, are permitted exclusively
under the terms of the Modified BSD license. You should have received
a copy of the license with this file. If not, please or visit:
http://tudat.tudelft.nl/LICENSE.
"""

import numpy as np
from matplotlib import pyplot as plt

from tudatpy.data import save2txt
from tudatpy import constants
from tudatpy.interface import spice
from tudatpy import numerical_simulation
from tudatpy.numerical_simulation import environment_setup
from tudatpy.numerical_simulation import propagation_setup

from tudatpy.util import result2array

# Start 35.4 years, 15 days and 3 hours after J2000, and propagate for 344 hours
simulation_start_epoch = 35.4 * constants.JULIAN_YEAR + 15.0 * constants.JULIAN_DAY + 3.0 * constants.JULIAN_DAY / 24.0
simulation_end_epoch = simulation_start_epoch + 344.0 * constants.JULIAN_DAY / 24.0


###########################################################################
# CREATE ENVIRONMENT ######################################################
###########################################################################

# Load spice kernels.
spice.load_standard_kernels()
spice.load_kernel("../data/juice_mat_crema_5_1_150lb_v01.bsp")

# Create settings for celestial bodies
bodies_to_create = ['Ganymede', 'Jupiter', 'Sun', 'Saturn', 'Europa', 'Io', 'Callisto']
global_frame_origin = 'Jupiter'
global_frame_orientation = 'ECLIPJ2000'
body_settings = environment_setup.get_default_body_settings(
    bodies_to_create, global_frame_origin, global_frame_orientation) # Create default body settings, usually from `spice`.

# Atmospheric model Ganymede (set before the bodies are created)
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

bodies.get("JUICE").mass = 2000  # kg
# Create aerodynamic coefficient interface settings, and add to vehicle
reference_area = 100 # reference area 100 m2
drag_coefficient = 1.2
aero_coefficient_settings = environment_setup.aerodynamic_coefficients.constant(
    reference_area, [drag_coefficient, 0, 0]
)
environment_setup.add_aerodynamic_coefficient_interface(
    bodies, "JUICE", aero_coefficient_settings)


# Create radiation pressure settings, and add to vehicle # • Cannonball radiation pressure from the Sun, including shadowing by
# Ganymede
reference_area_radiation = 100 # reference area 100 m2
radiation_pressure_coefficient = 1.2 # JUICE radiation pressure coefficient Cr=1.2,
occulting_bodies_dict = dict()
occulting_bodies_dict[ "Sun" ] = [ "Ganymede" ]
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

# Acceleration models acting on JUICE:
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

# Define required outputs
dependent_variables_to_save = [
                               propagation_setup.dependent_variable.relative_position('Ganymede', 'Jupiter'),
                               propagation_setup.dependent_variable.relative_velocity('Ganymede', 'Jupiter'),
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
# Compared: cases i and ii (without perturbations), and iii and iv (with them)
#############################################################################

###### PERTURBED iii-iv
numerical_cartesian_jupiter_perturbated = result2array(state_history)
with open('JUICEPropagationHistory_DependentVariables_Q4_iv.dat', 'r') as file:
    dependent_variables_Q4_iv_data = file.readlines()
# Convert the lines of the file to an array
n = len(dependent_variables_Q4_iv_data)
m = len(dependent_variables_Q4_iv_data[0].split())
dependent_variables_Q4_iv = np.zeros((n, m))
for i in range(n):
    dependent_variables_Q4_iv[i, :] = dependent_variables_Q4_iv_data[i].split()

# Position of JUICE relative to Ganymede, from the Jupiter-centred state
numerical_cartesian_jupiter_perturbated_Gs = numerical_cartesian_jupiter_perturbated[:,
                                             1:4] - dependent_variables_Q4_iv[:, 1:4]

with open('JUICEPropagationHistory_Q2.dat', 'r') as file:
    numerical_cartesian_ganymede_perturbated_data = file.readlines()
# Convert the lines of the file to an array
n = len(numerical_cartesian_ganymede_perturbated_data)
m = len(numerical_cartesian_ganymede_perturbated_data[0].split())
numerical_cartesian_ganymede_perturbated = np.zeros((n, m))
for i in range(n):
    numerical_cartesian_ganymede_perturbated[i, :] = numerical_cartesian_ganymede_perturbated_data[i].split()

delta_position_G_s_perturbated = np.linalg.norm(
    numerical_cartesian_jupiter_perturbated_Gs[:, 0:3] - numerical_cartesian_ganymede_perturbated[:, 1:4], axis=1)

###### UNPERTURBED i-ii
numerical_cartesian_jupiter_NONperturbated = result2array(state_history_unpert)
with open('JUICEPropagationHistory_DependentVariables_Q4_ii.dat', 'r') as file:
    dependent_variables_Q4_ii_data = file.readlines()
# Convert the lines of the file to an array
n = len(dependent_variables_Q4_ii_data)
m = len(dependent_variables_Q4_ii_data[0].split())
dependent_variables_Q4_ii = np.zeros((n, m))
for i in range(n):
    dependent_variables_Q4_ii[i, :] = dependent_variables_Q4_ii_data[i].split()

# Position of JUICE relative to Ganymede, from the Jupiter-centred state
numerical_cartesian_jupiter_NONperturbated_Gs = numerical_cartesian_jupiter_NONperturbated[:,
                                                1:4] - dependent_variables_Q4_ii[:, 1:4]

with open('JUICEPropagationHistory_Q1.dat', 'r') as file:
    numerical_cartesian_ganymede_NONperturbated_data = file.readlines()
# Convert the lines of the file to an array
n = len(numerical_cartesian_ganymede_NONperturbated_data)
m = len(numerical_cartesian_ganymede_NONperturbated_data[0].split())
numerical_cartesian_ganymede_NONperturbated = np.zeros((n, m))
for i in range(n):
    numerical_cartesian_ganymede_NONperturbated[i, :] = numerical_cartesian_ganymede_NONperturbated_data[i].split()

delta_position_G_s_NONperturbated = np.linalg.norm(
    numerical_cartesian_jupiter_NONperturbated_Gs[:, 0:3] - numerical_cartesian_ganymede_NONperturbated[:, 1:4], axis=1)


# Extract time and Kepler elements from dependent variables
time = dependent_variables.keys()
time_days = [t / constants.JULIAN_DAY - simulation_start_epoch / constants.JULIAN_DAY for t in time]


fig, ((ax1, ax2)) = plt.subplots(1, 2, figsize=(9, 5))

# ||Δr(t)||iii,iv
ax2.plot(time_days, delta_position_G_s_perturbated)
ax2.set_ylabel(r'$\|\Delta r_{G,s}(t)\|_{iii,iv}$')
ax2.set_title('Case iii-iv (with perturbations)')

# Eccentricity
ax1.plot(time_days, delta_position_G_s_NONperturbated)
ax1.set_ylabel(r'$\|\Delta r_{G,s}(t)\|_{i,ii}$')
ax1.set_title('Case i-ii (without perturbations)')

# Inclination

for ax in fig.get_axes():
    ax.set_xlabel('Time [days]')
    ax.set_xlim([min(time_days), max(time_days)])
    ax.grid()
plt.tight_layout()
plt.savefig('Figures/4_centre_of_propagation.png', dpi=130, bbox_inches='tight')
plt.show()


#############################################################################
### GETTING CARTESIAN DATA GANYMEDE-JUICE FROM
### THE DATA JUPITER-JUICE
#############################################################################
# Translation from the Jupiter-centred to the Ganymede-centred frame
#############################################################################


# Position of JUICE relative to Ganymede, from the Jupiter-centred state CASE ii
numerical_cartesian_jupiter_NONperturbated_Gs_withvel = numerical_cartesian_jupiter_NONperturbated - dependent_variables_Q4_ii
# Position of JUICE relative to Ganymede, from the Jupiter-centred state CASE iv
numerical_cartesian_jupiter_perturbated_Gs_withvel = numerical_cartesian_jupiter_perturbated - dependent_variables_Q4_iv


#############################################################################
### FFT for part C
#############################################################################
# Frequencies in the difference between the two centres of propagation
#############################################################################

# FFT $\|\delta r_{G,s}(t)\|_{iii,iv}$
w = np.fft.fft(delta_position_G_s_perturbated)
freqs = np.fft.fftfreq(len(delta_position_G_s_perturbated), 10)
true_w = np.abs(w)[freqs > 0]
true_freq = freqs[freqs > 0]

flag = np.argmax(true_w)
period_fft = 1/true_freq[flag]/86400
print(r'period $\|\delta r_{G,s}(t)\|_{iii,iv}$ days')
print(period_fft)
print(r'period $\|\delta r_{G,s}(t)\|_{iii,iv}$ in hours')
print(period_fft*24)

# FFT $\|\delta r_{G,s}(t)\|_{i,iii}$
w2 = np.fft.fft(delta_position_G_s_NONperturbated)
freqs2 = np.fft.fftfreq(len(delta_position_G_s_NONperturbated), 10)
true_w2 = np.abs(w2)[freqs2 > 0]
true_freq2 = freqs2[freqs2 > 0]

flag2 = np.argmax(true_w2)
period_fft2 = 1/true_freq2[flag2]/86400
print(r'period $\|\delta r_{G,s}(t)\|_{i,ii}$ days')
print(period_fft2)
print(r'period $\|\delta r_{G,s}(t)\|_{i,ii}$ hours')
print(period_fft2*24)

time_s = np.asarray([t for t in time])
time_s = time_s - time_s[0]
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9,9))
ax1.loglog(true_freq, true_w/len(time_s))
ax1.set_ylabel('Position Magnitude [m]')
ax1.set_xlabel('Frequency [Hz]')
ax1.set_title('Frequency of perturbation of position difference on JUICE, perturbed propagation')
ax1.grid()

ax2.loglog(true_freq2, true_w2/len(time_s))
ax2.set_ylabel('Position Magnitude [m]')
ax2.set_xlabel('Frequency [Hz]')
ax2.set_title('Frequency of perturbation of position difference on JUICE, unperturbed propagation')
ax2.grid()
plt.tight_layout()
plt.savefig('Figures/4_difference_spectrum.png', dpi=130, bbox_inches='tight')
plt.show()
