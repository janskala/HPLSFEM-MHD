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
  jacobi.cc params.cc resistivity.cc rosenbrock.cc lifted_mhd.cc postprocessor.cc output.cc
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
  ADD_EXECUTABLE(rosenbrock_test tests/rosenbrock.cc rosenbrock.cc)
  TARGET_INCLUDE_DIRECTORIES(rosenbrock_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
  DEAL_II_SETUP_TARGET(rosenbrock_test)
  ADD_EXECUTABLE(lifted_mhd_test tests/lifted_mhd.cc lifted_mhd.cc rosenbrock.cc
    equations.cc jacobi.cc params.cc resistivity.cc boundary.cc)
  TARGET_INCLUDE_DIRECTORIES(lifted_mhd_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
  DEAL_II_SETUP_TARGET(lifted_mhd_test)
  ADD_TEST(NAME dirk COMMAND dirk_test "${CMAKE_CURRENT_SOURCE_DIR}/params.prm")
  ADD_TEST(NAME resistivity_cap COMMAND resistivity_cap_test)
  ADD_TEST(NAME rosenbrock COMMAND rosenbrock_test)
  ADD_TEST(NAME lifted_mhd COMMAND lifted_mhd_test "${CMAKE_CURRENT_SOURCE_DIR}/params.prm")
  FILE(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/rosenbrock-smoke/results")
  ADD_TEST(NAME rosenbrock_smoke
    COMMAND "${CMAKE_COMMAND}"
      "-DPROGRAM=$<TARGET_FILE:${TARGET}>"
      "-DPARAMETERS=${CMAKE_CURRENT_SOURCE_DIR}/tests/rosenbrock-smoke.prm"
      "-DRUN_DIR=${CMAKE_CURRENT_BINARY_DIR}/rosenbrock-smoke"
      -DRANKS=1
      -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/rosenbrock-smoke.cmake")
  FILE(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/rosenbrock-cap-smoke/results")
  ADD_TEST(NAME rosenbrock_cap_smoke
    COMMAND "${CMAKE_COMMAND}"
      "-DPROGRAM=$<TARGET_FILE:${TARGET}>"
      "-DPARAMETERS=${CMAKE_CURRENT_SOURCE_DIR}/tests/rosenbrock-cap-smoke.prm"
      "-DRUN_DIR=${CMAKE_CURRENT_BINARY_DIR}/rosenbrock-cap-smoke"
      -DRANKS=1
      -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/rosenbrock-cap-smoke.cmake")
  IF(DEAL_II_MPIEXEC AND DEAL_II_MPIEXEC_NUMPROC_FLAG)
    ADD_TEST(NAME rosenbrock_mpi
      COMMAND "${DEAL_II_MPIEXEC}" ${DEAL_II_MPIEXEC_NUMPROC_FLAG} 2
        ${DEAL_II_MPIEXEC_PREFLAGS} $<TARGET_FILE:rosenbrock_test>
        ${DEAL_II_MPIEXEC_POSTFLAGS})
    SET_TESTS_PROPERTIES(rosenbrock_mpi PROPERTIES PROCESSORS 2)
    ADD_TEST(NAME lifted_mhd_mpi
      COMMAND "${DEAL_II_MPIEXEC}" ${DEAL_II_MPIEXEC_NUMPROC_FLAG} 2
        ${DEAL_II_MPIEXEC_PREFLAGS} $<TARGET_FILE:lifted_mhd_test>
        "${CMAKE_CURRENT_SOURCE_DIR}/params.prm" ${DEAL_II_MPIEXEC_POSTFLAGS})
    SET_TESTS_PROPERTIES(lifted_mhd_mpi PROPERTIES PROCESSORS 2)
    FILE(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/rosenbrock-smoke-mpi/results")
    ADD_TEST(NAME rosenbrock_smoke_mpi
      COMMAND "${CMAKE_COMMAND}"
        "-DPROGRAM=$<TARGET_FILE:${TARGET}>"
        "-DPARAMETERS=${CMAKE_CURRENT_SOURCE_DIR}/tests/rosenbrock-smoke.prm"
        "-DRUN_DIR=${CMAKE_CURRENT_BINARY_DIR}/rosenbrock-smoke-mpi"
        "-DMPIEXEC=${DEAL_II_MPIEXEC}"
        "-DNUMPROC_FLAG=${DEAL_II_MPIEXEC_NUMPROC_FLAG}"
        -DRANKS=2
        -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/rosenbrock-smoke.cmake")
    SET_TESTS_PROPERTIES(rosenbrock_smoke_mpi PROPERTIES PROCESSORS 2)
    FILE(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/rosenbrock-cap-smoke-mpi/results")
    ADD_TEST(NAME rosenbrock_cap_smoke_mpi
      COMMAND "${CMAKE_COMMAND}"
        "-DPROGRAM=$<TARGET_FILE:${TARGET}>"
        "-DPARAMETERS=${CMAKE_CURRENT_SOURCE_DIR}/tests/rosenbrock-cap-smoke.prm"
        "-DRUN_DIR=${CMAKE_CURRENT_BINARY_DIR}/rosenbrock-cap-smoke-mpi"
        "-DMPIEXEC=${DEAL_II_MPIEXEC}"
        "-DNUMPROC_FLAG=${DEAL_II_MPIEXEC_NUMPROC_FLAG}"
        -DRANKS=2
        -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/rosenbrock-cap-smoke.cmake")
    SET_TESTS_PROPERTIES(rosenbrock_cap_smoke_mpi PROPERTIES PROCESSORS 2)
  ENDIF()
  FILE(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/dirk-smoke/results")
  ADD_TEST(NAME dirk_stages
    COMMAND "${CMAKE_COMMAND}"
      "-DPROGRAM=$<TARGET_FILE:${TARGET}>"
      "-DPARAMETERS=${CMAKE_CURRENT_SOURCE_DIR}/tests/dirk-smoke.prm"
      "-DRUN_DIR=${CMAKE_CURRENT_BINARY_DIR}/dirk-smoke"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/dirk-smoke.cmake")
ENDIF()
