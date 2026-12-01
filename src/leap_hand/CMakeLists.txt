cmake_minimum_required(VERSION 3.19)
project(leap_hand)

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)
find_package(rclpy REQUIRED)
find_package(std_msgs REQUIRED)
find_package(rosidl_default_generators REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "srv/LeapVelocity.srv"
  "srv/LeapPosition.srv"
  "srv/LeapEffort.srv"
  "srv/LeapPosVelEff.srv"
  DEPENDENCIES std_msgs
)

ament_export_dependencies(rosidl_default_runtime)
# Use the workspace's locked NumPy/Dynamixel SDK, alongside Jazzy's messages.
get_filename_component(LEAP_WORKSPACE_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
set(LEAP_PYTHON_EXECUTABLE "${LEAP_WORKSPACE_ROOT}/.venv/bin/python" CACHE FILEPATH
  "Workspace Python containing NumPy and dynamixel-sdk")
if(NOT EXISTS "${LEAP_PYTHON_EXECUTABLE}")
  message(FATAL_ERROR "Run scripts/setup_ros_workspace.sh to prepare project Python")
endif()
ament_python_install_package(leap_hand_utils PACKAGE_DIR scripts/leap_hand_utils)
foreach(leap_script leaphand_node.py)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/scripts/${leap_script}")
  file(READ "${CMAKE_CURRENT_SOURCE_DIR}/scripts/${leap_script}" leap_source)
  string(REGEX REPLACE "^#![^\n]*" "#!${LEAP_PYTHON_EXECUTABLE}" leap_source "${leap_source}")
  file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/${leap_script}" "${leap_source}")
  file(CHMOD "${CMAKE_CURRENT_BINARY_DIR}/${leap_script}"
    PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE GROUP_READ GROUP_EXECUTE WORLD_READ WORLD_EXECUTE)
  install(PROGRAMS "${CMAKE_CURRENT_BINARY_DIR}/${leap_script}" DESTINATION lib/${PROJECT_NAME})
endforeach()

install(DIRECTORY config/ DESTINATION share/${PROJECT_NAME}/config)
install(FILES LICENSE PROVENANCE.json DESTINATION share/${PROJECT_NAME})

ament_package()
