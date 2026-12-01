# Modified by the LEAP retargeting contributors for workspace packaging.
cmake_minimum_required(VERSION 3.10)
project(rkk_hand_msgs)

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(std_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/HandDescription.msg"
  "msg/HandJoints.msg"
  DEPENDENCIES std_msgs geometry_msgs
)

ament_export_dependencies(rosidl_default_runtime)


install(FILES LICENSE PROVENANCE.json DESTINATION share/${PROJECT_NAME})

ament_package()
