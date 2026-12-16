if(RANKS EQUAL 1)
  set(command "${PROGRAM}" -p "${PARAMETERS}")
else()
  set(command "${MPIEXEC}" "${NUMPROC_FLAG}" "${RANKS}"
      "${PROGRAM}" -p "${PARAMETERS}")
endif()
execute_process(
  COMMAND ${command}
  WORKING_DIRECTORY "${RUN_DIR}"
  RESULT_VARIABLE result
  OUTPUT_VARIABLE output
  ERROR_VARIABLE error
  TIMEOUT 120)
if(NOT result STREQUAL "0")
  message(FATAL_ERROR "Rosenbrock cap smoke test failed:\n${output}\n${error}")
endif()
if(NOT output MATCHES "Rosenbrock-W2 cap event at time 0\\.")
  message(FATAL_ERROR "The cap crossing was not localized:\n${output}")
endif()
if(NOT output MATCHES
   "Rosenbrock-W2 time=0\\.0012 accepted=[1-9][0-9]* rejected=[0-9]+ cap_events=1")
  message(FATAL_ERROR "The cap run did not finish with one localized event:\n${output}")
endif()
if(NOT EXISTS "${RUN_DIR}/results/f00001.pvtu")
  message(FATAL_ERROR "The cap-run final output is missing.")
endif()
