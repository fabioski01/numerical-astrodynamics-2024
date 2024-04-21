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

norm_K_rkf = np.zeros(20)
norm_K_euler = np.zeros(20)
delta_K_rkf = np.zeros(20)
norm_K_rkf_theory = np.zeros(20)
norm_K_euler_theory = np.zeros(20)
delta_K_euler = np.zeros(20)

step_per_run = 600.0

# Perform 20 individual steps
for i in range(20):

    # Compute initial time of current step
    current_start_time = current_phase_start_time + i * step_per_run

    # Compute initial state of current step
    initial_state = spice.get_body_cartesian_state_at_epoch(
        target_body_name="JUICE",
        observer_body_name='Ganymede',
        reference_frame_name=global_frame_orientation,
        aberration_corrections="NONE",
        ephemeris_time=current_start_time
    )
    r = np.linalg.norm(initial_state[:3])

    '''
    RKF
    '''
    # Define propagator settings, terminate after 300 s.
    time_step = 300.0
    p = 7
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
    mu_gany = bodies.get_body(
        central_body).gravitational_parameter
    keplerian_solution_difference = get_difference_wrt_kepler_orbit(
        dynamics_simulator.state_history, mu_gany)
    local_truncation_error = np.asarray(
        list(keplerian_solution_difference.values())[-1])
    print(np.linalg.norm(local_truncation_error))
    K = local_truncation_error / (time_step**(p + 1))
    norm_K_rkf[i] = np.linalg.norm(K[:3])
    # theory
    n = np.sqrt(mu_gany/(r**3))
    norm_K_rkf_theory[i] = n**8 * r / math.factorial(8)
    delta_K_rkf[i] = r * (n**9) / math.factorial(9) * time_step
    '''
    Euler
    '''
    # Define propagator settings, terminate after 10 s.
    time_step = 10.0
    p = 1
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
    mu_gany = bodies.get_body(
        central_body).gravitational_parameter
    keplerian_solution_difference = get_difference_wrt_kepler_orbit(
        dynamics_simulator.state_history, mu_gany)
    local_truncation_error = np.asarray(
        list(keplerian_solution_difference.values())[-1])
    K = local_truncation_error / (time_step ** (p + 1))
    norm_K_euler[i] = np.linalg.norm(K[:3])
    norm_K_euler_theory[i] = mu_gany/(2*(r**2))
    delta_K_euler[i] = r * (n**3) / math.factorial(3) * time_step

time_rkf = [i*600/3600 for i in range(20)]
plt.figure()
plt.plot(time_rkf, norm_K_rkf)
plt.xlabel('Relative time [hours]', size=16)
plt.ylabel(r'$\| \mathbf{K_r}\|$ [m/$s^8$]', size=16)
plt.grid()
plt.tight_layout()
plt.savefig('Plots/Q5_K_rfk.png')

plt.figure()
plt.plot(time_rkf, norm_K_euler)
plt.xlabel('Relative time [hours]', size=16)
plt.ylabel(r'$\| \mathbf{K_r}\|$ [m/$s^2$]', size=16)
plt.grid()
plt.tight_layout()
plt.savefig('Plots/Q5_K_euler.png')

plt.figure()
plt.plot(time_rkf, norm_K_rkf, label=r'$\|K_r(t)\|_{computed}$')
plt.plot(time_rkf, norm_K_rkf_theory, label=r'$\|K_r(t)\|_{theoretical}$')
plt.xlabel('Relative time [hours]', size=16)
plt.ylabel(r'$\| \mathbf{K_r}\|$ [m/$s^8$]', size=16)
plt.legend()
plt.grid()
plt.tight_layout()
plt.savefig('Plots/Q5_K_rfk_theory.png')

plt.figure()
plt.plot(time_rkf, norm_K_euler, label=r'$\|K_r(t)\|_{computed}$')
plt.plot(time_rkf, norm_K_euler_theory, linestyle='dashed',
         label=r'$\|K_r(t)\|_{theoretical}$')
plt.xlabel('Relative time [hours]', size=16)
plt.ylabel(r'$\| \mathbf{K_r}\|$ [m/$s^2$]', size=16)
plt.legend()
plt.grid()
plt.tight_layout()
plt.savefig('Plots/Q5_K_euler_theory.png')

# Question D
plt.figure()
plt.plot(time_rkf, norm_K_rkf-norm_K_rkf_theory)
# plt.plot(time_rkf, delta_K_rkf)
plt.savefig('Plots/Q5_d_rkf.png')
plt.figure()
plt.plot(time_rkf, norm_K_euler-norm_K_euler_theory)
plt.plot(time_rkf, delta_K_euler)
plt.savefig('Plots/Q5_d_euler.png')


