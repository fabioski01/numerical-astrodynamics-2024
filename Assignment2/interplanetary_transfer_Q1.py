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
from mpl_toolkits.mplot3d import Axes3D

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
# NEW STUFF ###############################################################
###########################################################################
numerical_cartesian_elements = result2array(state_history)
lambert_cartesian_elements = result2array(lambert_history)

# for plotting
dependent_variables = dynamics_simulator.dependent_variable_history
# Extract time and Kepler elements from dependent variables
kepler_elements = np.vstack(list(dependent_variables.values()))
time = dependent_variables.keys()
time_days = [t / constants.JULIAN_DAY - departure_epoch / constants.JULIAN_DAY for t in time]

#%%
#plotting

fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(9, 9))
#fig.suptitle('difference between numerical and analytical Cartesian elements
# x position
x_pos_diff = numerical_cartesian_elements[:, 1] - lambert_cartesian_elements[:,1]
ax1.plot(time_days, x_pos_diff)
ax1.set_ylabel('x direction')
ax1.set_title('Position difference [m]')
# y  position
y_pos_diff = numerical_cartesian_elements[:, 2] - lambert_cartesian_elements[:,2]
ax2.plot(time_days, y_pos_diff)
ax2.set_ylabel('y direction')
# z  position
z_pos_diff = (numerical_cartesian_elements[:, 3]) - lambert_cartesian_elements[:,3]
ax3.plot(time_days, z_pos_diff)
ax3.set_ylabel('z direction')

for ax in fig.get_axes():
    ax.set_xlabel('Time [days]')
    #ax.set_xlim([min(time_days), max(time_days)])
    ax.grid()
plt.tight_layout()
plt.show()

#3D PLOT
# Creating the figure
fig = plt.figure(figsize=(12,12))
ax = fig.add_subplot(111, projection='3d')

# Extracting x, y, and z coordinates
x_3dplot = lambert_cartesian_elements[:, 1]
y_3dplot = lambert_cartesian_elements[:, 2]
z_3dplot = lambert_cartesian_elements[:, 3]

# Plotting
ax.plot3D(x_3dplot, y_3dplot, z_3dplot, 'red')  # For a line plot
# ax.scatter3D(x, y, z, c=z, cmap='Greens')  # For a scatter plot

# Adding labels
ax.set_xlabel('X')
ax.set_ylabel('Y')
ax.set_zlabel('Z')

# Display the plot
plt.tight_layout()
plt.show()

