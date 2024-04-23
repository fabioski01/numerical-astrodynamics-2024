'''
Copyright (c) 2010-2020, Delft University of Technology
All rigths reserved

This file is part of the Tudat. Redistribution and use in source and
binary forms, with or without modification, are permitted exclusively
under the terms of the Modified BSD license. You should have received
a copy of the license with this file. If not, please or visit:
http://tudat.tudelft.nl/LICENSE.
'''

import os

import numpy as np

from integrator_analysis_helper_functions import *
import matplotlib.pyplot as plt
import math
current_directory = os.getcwd()

spice.load_standard_kernels()
spice.load_kernel(current_directory + "/juice_mat_crema_5_1_150lb_v01.bsp")

bodies = create_bodies()

# Define settings for orbit only, unperturbed only
current_phase = 1
central_body = "Ganymede"
bodies_to_integrate = ["JUICE"]
central_bodies = [central_body]
current_phase_start_time = initial_times_per_phase[current_phase]
acceleration_models = get_unperturbed_accelerations(central_body, bodies)

# Initializing empty arrays
norm_K_RKF = np.zeros(20)
norm_K_RKF_theory = np.zeros(20)
difference_RKF = np.zeros(20)

norm_K_Euler = np.zeros(20)
norm_K_Euler_theory = np.zeros(20)
difference_Euler = np.zeros(20)

step_multiplier = 600.0

# Perform 20 individual steps
for i in range(20):

    # Compute initial time of current step
    current_start_time = current_phase_start_time + i * step_multiplier

    # Compute initial state of current step
    initial_state = spice.get_body_cartesian_state_at_epoch(
        target_body_name="JUICE",
        observer_body_name='Ganymede',
        reference_frame_name=global_frame_orientation,
        aberration_corrections="NONE",
        ephemeris_time=current_start_time
    )
    r = np.linalg.norm(initial_state[:3])

    ######## RKF78
    # Define propagator settings, terminate after 300 s.
    time_step = 300.0
    p_order = 7
    termination_time = current_start_time + time_step
    termination_settings = propagation_setup.propagator.time_termination(
        termination_time, terminate_exactly_on_final_condition=True)
    # Get fixed step RKF78 integrator settings
    integrator_settings = get_fixed_step_size_integrator_settings(
        current_start_time, time_step)
    propagator_settings = propagation_setup.propagator.translational(
            central_bodies,
            acceleration_models,
            bodies_to_integrate,
            initial_state,
            current_start_time,
            integrator_settings,
            termination_settings
    )
    # Propagate Dynamics
    dynamics_simulator = numerical_simulation.create_dynamics_simulator(
                bodies, propagator_settings)
    mu_ganymede = bodies.get_body(
        central_body).gravitational_parameter
    keplerian_solution_difference = get_difference_wrt_kepler_orbit(
        dynamics_simulator.state_history, mu_ganymede)
    local_truncation_error = np.asarray(
        list(keplerian_solution_difference.values())[-1])
    print(np.linalg.norm(local_truncation_error))
    K = local_truncation_error / (time_step**(p_order + 1))
    norm_K_RKF[i] = np.linalg.norm(K[:3])
    # theory
    n = np.sqrt(mu_ganymede/(r**3))
    norm_K_RKF_theory[i] = n**8 * r / math.factorial(8)
    difference_RKF[i] = r * (n**9) / math.factorial(9) * time_step

    ######## EULER
    # Define propagator settings, terminate after 10 s.
    time_step = 10.0
    p_order = 1
    termination_time = current_start_time + time_step
    termination_settings = propagation_setup.propagator.time_termination(
        termination_time, terminate_exactly_on_final_condition=True)
    # Get fixed step RKF78 integrator settings
    coefficient_set_euler = propagation_setup.integrator.euler_forward
    integrator_settings = (
        propagation_setup.integrator.runge_kutta_fixed_step_size(
            time_step, coefficient_set_euler))
    propagator_settings = propagation_setup.propagator.translational(
        central_bodies,
        acceleration_models,
        bodies_to_integrate,
        initial_state,
        current_start_time,
        integrator_settings,
        termination_settings
    )
    # Propagate Dynamics
    dynamics_simulator = numerical_simulation.create_dynamics_simulator(
        bodies, propagator_settings)
    mu_ganymede = bodies.get_body(
        central_body).gravitational_parameter
    keplerian_solution_difference = get_difference_wrt_kepler_orbit(
        dynamics_simulator.state_history, mu_ganymede)
    local_truncation_error = np.asarray(
        list(keplerian_solution_difference.values())[-1])
    K = local_truncation_error / (time_step ** (p_order + 1))
    norm_K_Euler[i] = np.linalg.norm(K[:3])
    norm_K_Euler_theory[i] = mu_ganymede/(2*(r**2))
    difference_Euler[i] = r * (n**3) / math.factorial(3) * time_step

time_rkf = [i*600/3600 for i in range(20)]

##############################################
### PART A ###################################
##############################################
# Plot ||Kr(t)|| as a function of time, with Kr being the first three entries of the vector K.
plt.figure()
plt.title(r'$\| \mathbf{K_r}\|$ as a function of time')

plt.plot(time_rkf, norm_K_RKF)
plt.xlabel('Time [hr]')
plt.ylabel(r'$\| \mathbf{K_r}\|$ [m/$s^8$]')
plt.grid()

##############################################
### PART B ###################################
##############################################
# Derive and plot the theoretical value of ||Kr(t)|| for each point along the orbit.
plt.figure()
plt.title(r'Theoretical value of $\| \mathbf{K_r}\|$ as a function of time')
plt.plot(time_rkf, norm_K_Euler)
plt.xlabel('Time [hr]')
plt.ylabel(r'$\| \mathbf{K_r}\|$ [m/$s^2$]')
plt.grid()

##############################################
### PART C ###################################
##############################################
# # Plot both the theoretical and numerical values (computed w.r.t. the analytical solution) of ||Kr(t)|| as a function of time.

# Create a figure and a set of subplots
fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(12, 7))
fig.suptitle(r'Theoretical and numerical values (computed w.r.t. the analytical solution) of $\| \mathbf{K_r}\|$ as a function of time')

# Plot on the first subplot
axes[0].plot(time_rkf, norm_K_RKF, label=r'$\|K_r(t)\|_{computed}$')
axes[0].plot(time_rkf, norm_K_RKF_theory, label=r'$\|K_r(t)\|_{theoretical}$')
axes[0].set_xlabel('Time [hr]')
axes[0].set_ylabel(r'$\| \mathbf{K_r}\|$ [m/$s^8$]')
axes[0].legend()
axes[0].set_title('RK7(8)')
axes[0].grid()

# Plot on the second subplot
axes[1].plot(time_rkf, norm_K_Euler, label=r'$\|K_r(t)\|_{computed}$', linestyle='-')
axes[1].plot(time_rkf, norm_K_Euler_theory, linestyle='dotted', label=r'$\|K_r(t)\|_{theoretical}$')
axes[1].set_xlabel('Time [hr]')
axes[1].set_ylabel(r'$\| \mathbf{K_r}\|$ [m/$s^2$]')
axes[1].legend()
axes[1].set_title('Euler')
axes[1].grid()

plt.show()

##############################################
### PART D ###################################
##############################################
# plt.figure()
# plt.plot(time_rkf, norm_K_RKF-norm_K_RKF_theory)
# plt.plot(time_rkf, difference_RKF)
# plt.figure()
# plt.plot(time_rkf, norm_K_Euler-norm_K_Euler_theory)
# plt.plot(time_rkf, difference_Euler)