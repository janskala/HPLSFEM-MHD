if(RANKS EQUAL 1)
  set(command "${PROGRAM}" -p "${PARAMETERS}")
else()
  set(command "${MPIEXEC}" "${NUMPROC_FLAG}" "${RANKS}"
      "${PROGRAM}" -p "${PARAMETERS}")
endif()
file(REMOVE "${RUN_DIR}/results/f00001.pvtu")
execute_process(
  COMMAND ${command}
  WORKING_DIRECTORY "${RUN_DIR}"
  RESULT_VARIABLE result
  OUTPUT_VARIABLE output
  ERROR_VARIABLE error
  TIMEOUT 120)
if(NOT result STREQUAL "0")
  message(FATAL_ERROR "Rosenbrock smoke test failed (${result}):\n${output}\n${error}")
endif()
if(NOT output MATCHES "Rosenbrock-W2 time=2e-05 accepted=[1-9][0-9]* rejected=[0-9]+")
  message(FATAL_ERROR "Rosenbrock did not finish the requested time:\n${output}")
endif()
if(NOT EXISTS "${RUN_DIR}/results/f00001.pvtu")
  message(FATAL_ERROR "Rosenbrock final output is missing.")
endif()

file(READ "${PARAMETERS}" baseline_parameters)
string(REPLACE "set Time integration = 6" "set Time integration = 0"
       baseline_parameters "${baseline_parameters}")
string(REPLACE "set Total time = 2e-5" "set Total time = 0"
       baseline_parameters "${baseline_parameters}")
file(MAKE_DIRECTORY "${RUN_DIR}/baseline/results")
file(WRITE "${RUN_DIR}/baseline.prm" "${baseline_parameters}")
if(RANKS EQUAL 1)
  set(baseline_command "${PROGRAM}" -p "${RUN_DIR}/baseline.prm")
else()
  set(baseline_command "${MPIEXEC}" "${NUMPROC_FLAG}" "${RANKS}"
      "${PROGRAM}" -p "${RUN_DIR}/baseline.prm")
endif()
execute_process(
  COMMAND ${baseline_command}
  WORKING_DIRECTORY "${RUN_DIR}/baseline"
  RESULT_VARIABLE baseline_result
  OUTPUT_VARIABLE baseline_output
  ERROR_VARIABLE baseline_error
  TIMEOUT 120)
if(NOT baseline_result STREQUAL "0")
  message(FATAL_ERROR "Initial-state baseline failed:\n${baseline_output}\n${baseline_error}")
endif()
math(EXPR last_rank "${RANKS} - 1")
foreach(rank RANGE ${last_rank})
  if(rank LESS 10)
    set(rank_id "000${rank}")
  else()
    message(FATAL_ERROR "Unsupported smoke-test rank count.")
  endif()
  file(READ "${RUN_DIR}/results/o00000.${rank_id}.vtu" initial)
  file(READ "${RUN_DIR}/results/o00001.${rank_id}.vtu" final)
  file(READ "${RUN_DIR}/baseline/results/o00000.${rank_id}.vtu" baseline)
  if(NOT initial MATCHES "NumberOfCells=\"[1-9][0-9]*\"")
    message(FATAL_ERROR "Rank ${rank} did not own any cells.")
  endif()
  foreach(field rho u u_z B B_z p)
    string(REGEX MATCH "<DataArray[^>]*Name=\"${field}\"[^>]*>[^<]*</DataArray>"
           actual_field "${initial}")
    string(REGEX MATCH "<DataArray[^>]*Name=\"${field}\"[^>]*>[^<]*</DataArray>"
           baseline_field "${baseline}")
    if(actual_field STREQUAL "" OR NOT actual_field STREQUAL baseline_field)
      message(FATAL_ERROR "Initial dynamic field ${field} changed on rank ${rank}.")
    endif()
  endforeach()

  string(REGEX MATCH "<DataArray[^>]*Name=\"u\"[^>]*>[^<]*</DataArray>"
         initial_velocity "${initial}")
  string(REGEX MATCH "<DataArray[^>]*Name=\"u\"[^>]*>[^<]*</DataArray>"
         final_velocity "${final}")
  if(initial_velocity STREQUAL final_velocity)
    message(FATAL_ERROR "The dynamic solution did not evolve on rank ${rank}.")
  endif()
endforeach()

file(READ "${PARAMETERS}" unsupported_parameters)
string(REPLACE "set eta method = 0" "set eta method = 1"
       unsupported_parameters "${unsupported_parameters}")
string(REPLACE "set eta param 1 = 0.01"
       "set eta param 1 = 10\n  set eta param 2 = 0.001"
       unsupported_parameters "${unsupported_parameters}")
file(WRITE "${RUN_DIR}/unsupported.prm" "${unsupported_parameters}")
if(RANKS EQUAL 1)
  set(unsupported_command "${PROGRAM}" -p "${RUN_DIR}/unsupported.prm")
else()
  set(unsupported_command "${MPIEXEC}" "${NUMPROC_FLAG}" "${RANKS}"
      "${PROGRAM}" -p "${RUN_DIR}/unsupported.prm")
endif()
execute_process(
  COMMAND ${unsupported_command}
  WORKING_DIRECTORY "${RUN_DIR}"
  RESULT_VARIABLE unsupported_result
  OUTPUT_VARIABLE unsupported_output
  ERROR_VARIABLE unsupported_error
  TIMEOUT 120)
if(unsupported_result STREQUAL "0" OR
   NOT "${unsupported_output}${unsupported_error}" MATCHES
       "does not yet support current-density resistivity")
  message(FATAL_ERROR
    "Unsupported resistivity was not rejected explicitly:\n${unsupported_output}\n${unsupported_error}")
endif()
