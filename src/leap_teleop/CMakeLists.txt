cmake_minimum_required(VERSION 3.16)
project(leap_teleop)

find_package(ament_cmake REQUIRED)

# The robotics/ML dependencies are pinned in requirements.txt, while ROS dependencies
# come from the sourced ROS installation. Keep one editable Python installation
# instead of copying a second version of the library into the colcon overlay.
get_filename_component(LEAP_WORKSPACE_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
set(LEAP_PYTHON_EXECUTABLE "${LEAP_WORKSPACE_ROOT}/.venv/bin/python" CACHE FILEPATH
  "Python 3.12 environment containing the editable leap-retargeting package")
if(NOT EXISTS "${LEAP_PYTHON_EXECUTABLE}")
  message(FATAL_ERROR
    "Project Python is missing: ${LEAP_PYTHON_EXECUTABLE}. Run scripts/setup_ros_workspace.sh first.")
endif()
execute_process(
  COMMAND "${LEAP_PYTHON_EXECUTABLE}" -c
    "import sys, pathlib, leap_retargeting, rclpy; assert sys.version_info[:2] == (3, 12); assert pathlib.Path(leap_retargeting.__file__).resolve().parent == pathlib.Path(sys.argv[1]).resolve() / 'src/leap_retargeting', 'Run scripts/setup_ros_workspace.sh to install this workspace’s editable Python package'"
    "${LEAP_WORKSPACE_ROOT}"
  RESULT_VARIABLE leap_python_status
  ERROR_VARIABLE leap_python_error
)
if(NOT leap_python_status EQUAL 0)
  message(FATAL_ERROR
    "Project Python/ROS dependencies are unavailable. Run scripts/setup_ros_workspace.sh.\n${leap_python_error}")
endif()

function(leap_install_node executable mode)
  set(LEAP_NODE_MODE "${mode}")
  configure_file(node.py.in "${CMAKE_CURRENT_BINARY_DIR}/${executable}" @ONLY)
  install(PROGRAMS "${CMAKE_CURRENT_BINARY_DIR}/${executable}"
    DESTINATION "lib/${PROJECT_NAME}")
endfunction()

leap_install_node(rokoko_input rokoko)
leap_install_node(leap_retargeter retarget)
leap_install_node(leap_physical_control physical)
leap_install_node(leap_sim_hands hands)
leap_install_node(leap_calibrate calibrate)
install(DIRECTORY launch config
  DESTINATION "share/${PROJECT_NAME}"
  FILES_MATCHING PATTERN "*.py" PATTERN "*.yaml" PATTERN "*.xml")

ament_package()
