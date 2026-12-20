##
#  CMake script for the step-32 tutorial program:
##

# Set the name of the project and target:
SET(TARGET "HPLSFEM-MHD")

# Declare all source files the target consists of. Here, this is only
# the one step-X.cc file, but as you expand your project you may wish
# to add other source files as well. If your project becomes much larger,
# you may want to either replace the following statement by something like
#  FILE(GLOB_RECURSE TARGET_SRC  "source/*.cc")
#  FILE(GLOB_RECURSE TARGET_INC  "include/*.h")
#  SET(TARGET_SRC ${TARGET_SRC}  ${TARGET_INC})
# or switch altogether to the large project CMakeLists.txt file discussed
# in the "CMake in user projects" page accessible from the "User info"
# page of the documentation.
SET(TARGET_SRC
  ${TARGET}.cc problem.cc refine.cc initcon.cc equations.cc boundary.cc
  jacobi.cc params.cc resistivity.cc postprocessor.cc output.cc
  complete_elliptic_integrals.cc
  )

# Define the output that should be cleaned:
SET(CLEAN_UP_FILES *.vtu *.pvtu *.visit)
SET(CMAKE_EXE_LINKER_FLAGS "-fuse-ld=bfd")

# Usually, you will not need to modify anything beyond this point...

CMAKE_MINIMUM_REQUIRED(VERSION 3.3.0)

FIND_PACKAGE(deal.II 9.7.0 QUIET
  HINTS ${deal.II_DIR} ${DEAL_II_DIR} ../ ../../ $ENV{DEAL_II_DIR}
  )
IF(NOT ${deal.II_FOUND})
  MESSAGE(FATAL_ERROR "\n"
    "*** Could not locate a (sufficiently recent) version of deal.II. ***\n\n"
    "You may want to either pass a flag -DDEAL_II_DIR=/path/to/deal.II to cmake\n"
    "or set an environment variable \"DEAL_II_DIR\" that contains this path."
    )
ENDIF()

#
# Are all dependencies fulfilled?
#
IF(NOT DEAL_II_WITH_MPI OR NOT DEAL_II_WITH_P4EST OR NOT DEAL_II_WITH_TRILINOS) # keep in one line
  MESSAGE(FATAL_ERROR "
Error! The deal.II library found at ${DEAL_II_PATH} was not configured with
    DEAL_II_WITH_MPI = ON
    DEAL_II_WITH_P4EST = ON
    DEAL_II_WITH_TRILINOS = ON
One or all of these are OFF in your installation but are required for this tutorial step."
    )
ENDIF()

DEAL_II_INITIALIZE_CACHED_VARIABLES()
PROJECT(${TARGET})
DEAL_II_INVOKE_AUTOPILOT()

OPTION(HPLSFEM_ENABLE_TIMERS "Enable deal.II timers and scaling measurements" OFF)
IF(HPLSFEM_ENABLE_TIMERS)
  TARGET_COMPILE_DEFINITIONS(${TARGET} PRIVATE USE_TIMER)
ENDIF()

OPTION(HPLSFEM_BUILD_TESTS "Build focused regression tests" OFF)
IF(HPLSFEM_BUILD_TESTS)
  ENABLE_TESTING()
  ADD_EXECUTABLE(dirk_test
    tests/dirk.cc equations.cc jacobi.cc params.cc resistivity.cc)
  TARGET_INCLUDE_DIRECTORIES(dirk_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
  DEAL_II_SETUP_TARGET(dirk_test)
  ADD_EXECUTABLE(resistivity_cap_test tests/resistivity_cap.cc resistivity.cc)
  TARGET_INCLUDE_DIRECTORIES(resistivity_cap_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
  DEAL_II_SETUP_TARGET(resistivity_cap_test)
  ADD_EXECUTABLE(surrogate_test tests/surrogate.cc)
  TARGET_INCLUDE_DIRECTORIES(surrogate_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
  DEAL_II_SETUP_TARGET(surrogate_test)
  ADD_EXECUTABLE(current_scaling_test tests/current_scaling.cc)
  TARGET_INCLUDE_DIRECTORIES(current_scaling_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
  DEAL_II_SETUP_TARGET(current_scaling_test)
  ADD_TEST(NAME dirk COMMAND dirk_test "${CMAKE_CURRENT_SOURCE_DIR}/params.prm")
  ADD_TEST(NAME resistivity_cap COMMAND resistivity_cap_test)
  ADD_TEST(NAME surrogate COMMAND surrogate_test)
  ADD_TEST(NAME current_scaling COMMAND current_scaling_test)
  FILE(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/dirk-smoke/results")
  ADD_TEST(NAME dirk_stages
    COMMAND "${CMAKE_COMMAND}"
      "-DPROGRAM=$<TARGET_FILE:${TARGET}>"
      "-DPARAMETERS=${CMAKE_CURRENT_SOURCE_DIR}/tests/dirk-smoke.prm"
      "-DRUN_DIR=${CMAKE_CURRENT_BINARY_DIR}/dirk-smoke"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/dirk-smoke.cmake")
  ADD_TEST(NAME surrogate_modes
    COMMAND "${CMAKE_COMMAND}"
      "-DPROGRAM=$<TARGET_FILE:${TARGET}>"
      "-DPARAMETERS=${CMAKE_CURRENT_SOURCE_DIR}/tests/dirk-smoke.prm"
      "-DRUN_DIR=${CMAKE_CURRENT_BINARY_DIR}/surrogate-modes"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/surrogate-modes.cmake")
  ADD_TEST(NAME current_scaling_modes
    COMMAND "${CMAKE_COMMAND}"
      "-DPROGRAM=$<TARGET_FILE:${TARGET}>"
      "-DPARAMETERS=${CMAKE_CURRENT_SOURCE_DIR}/tests/dirk-smoke.prm"
      "-DRUN_DIR=${CMAKE_CURRENT_BINARY_DIR}/current-scaling-modes"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/current-scaling-modes.cmake")
  FIND_PACKAGE(PythonInterp 3.7 QUIET)
  IF(PYTHONINTERP_FOUND AND HPLSFEM_ENABLE_TIMERS)
    ADD_TEST(NAME mpi_scaling
      COMMAND "${CMAKE_COMMAND}" -E env
        "HPLSFEM_TEST_PROGRAM=$<TARGET_FILE:${TARGET}>"
        "${PYTHON_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_scaling.py")
  ENDIF()
ENDIF()
