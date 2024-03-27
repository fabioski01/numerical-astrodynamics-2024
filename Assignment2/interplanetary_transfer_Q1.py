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

from tudatpy.util import result2array # I added this
from matplotlib import pyplot as plt

# Load spice kernels.
spice.load_standard_kernels( )

# Define directory where simulation output will be written
output_directory = "./SimulationOutput/"

###########################################################################
# RUN CODE FOR QUESTION 1 #################################################
###########################################################################

# Create body objects
bodies = create_simulation_bodies( )

# Create Lambert arc state model
lambert_arc_ephemeris = get_lambert_problem_result(bodies, target_body, departure_epoch, arrival_epoch)

# Create propagation settings and propagate dynamics
termination_settings = propagation_setup.propagator.time_termination( arrival_epoch )
dynamics_simulator = propagate_trajectory( departure_epoch, termination_settings, bodies, lambert_arc_ephemeris,
                     use_perturbations = False)

# Write results to file
write_propagation_results_to_file(
    dynamics_simulator, lambert_arc_ephemeris, "Q1",output_directory)

# Extract state history from dynamics simulator
state_history = dynamics_simulator.state_history

# Evaluate the Lambert arc model at each of the epochs in the state_history
lambert_history = get_lambert_arc_history( lambert_arc_ephemeris, state_history )

#%%
###########################################################################
# NEW STUFF #################################################
###########################################################################
numerical_cartesian_elements = result2array(state_history)

# for plotting
dependent_variables = dynamics_simulator.dependent_variable_history
# Extract time and Kepler elements from dependent variables
kepler_elements = np.vstack(list(dependent_variables.values()))
time = dependent_variables.keys()
time_days = [t / constants.JULIAN_DAY - departure_epoch / constants.JULIAN_DAY for t in time]

#%%
#plotting

fig, ((ax1, ax4), (ax2, ax5), (ax3, ax6)) = plt.subplots(3, 2, figsize=(9, 9))
#fig.suptitle('difference between numerical and analytical Cartesian elements
# x position
x_pos_diff = numerical_cartesian_elements[:, 1] - lambert_history[:,1]
ax1.plot(time_days, x_pos_diff)
ax1.set_ylabel('x direction')
ax1.set_title('Position difference [m]')
# y  position
y_pos_diff = numerical_cartesian_elements[:, 2] - lambert_history[:,2]
ax2.plot(time_days, y_pos_diff)
ax2.set_ylabel('y direction [m]')
# z  position
z_pos_diff = numerical_cartesian_elements[:, 3] - lambert_history[:,3]
ax3.plot(time_days, z_pos_diff)
ax3.set_ylabel('z direction [m]')
# x velocity
x_vel_diff = numerical_cartesian_elements[:, 4] - lambert_history[:,4]
ax4.plot(time_days, x_vel_diff)
ax4.set_title('Velocity difference [m]')
# ax4.set_ylabel('x_vel_diff [m/s]')
# y velocity
y_vel_diff = numerical_cartesian_elements[:, 5] - lambert_history[:,5]
ax5.plot(time_days, y_vel_diff)
# ax5.set_ylabel('y_vel_diff [m/s]')
# z  velocity
z_vel_diff = numerical_cartesian_elements[:, 6] - lambert_history[:,6]
ax6.plot(time_days, z_vel_diff)
# ax6.set_ylabel('z_vel_diff [m/s')

for ax in fig.get_axes():
    ax.set_xlabel('Time [days]')
    #ax.set_xlim([min(time_days), max(time_days)])
    ax.grid()
plt.tight_layout()
plt.show()

