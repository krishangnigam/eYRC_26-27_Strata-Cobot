#!/usr/bin/env python3


'''
*****************************************************************************************
*
*        		===============================================
*           		        StrataCobot (SC) Theme (eYRC 2026-27)
*        		===============================================
*
*  This launch file starts the Task 4A ore detection node of StrataCobot (SC) Theme
*  (eYRC 2026-27) on the real camera.
*
*****************************************************************************************
'''

# Team ID:          6494
# Author List:      Krishang Nigam, Harshil Jayswal, Masum Pancholi, Divy Vaghasiya
# Filename:         task4A.launch.py
# Functions:        generate_launch_description
# Nodes:            task4a.py (algorithms package)
#
# Usage:            ros2 launch algorithms task4A.launch.py
#                   ros2 launch algorithms task4A.launch.py show_window:=false
#                   ros2 launch algorithms task4A.launch.py use_sim_time:=true   (simulation / bag with /clock)


################### IMPORT MODULES #######################

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


##################### FUNCTION DEFINITION #######################

def generate_launch_description():
    '''
    Description:    Starts task4a.py with use_sim_time off (the lab has no /clock) and the
                    detection window on, both changeable from the command line.

    Returns:
        description     (LaunchDescription):    the node to start
    '''
    use_sim_time = LaunchConfiguration('use_sim_time')
    show_window = LaunchConfiguration('show_window')
    return LaunchDescription([
        DeclareLaunchArgument('use_sim_time', default_value='false'),
        DeclareLaunchArgument('show_window', default_value='true'),
        Node(
            package='algorithms',
            executable='task4a.py',
            name='task4a_ore_tf',
            output='screen',
            emulate_tty=True,
            parameters=[{
                'use_sim_time': ParameterValue(use_sim_time, value_type=bool),
                'show_window': ParameterValue(show_window, value_type=bool),
            }],
        ),
    ])
