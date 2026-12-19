execute_process(
  COMMAND "${PROGRAM}" -p "${PARAMETERS}"
  WORKING_DIRECTORY "${RUN_DIR}"
  RESULT_VARIABLE result
  OUTPUT_VARIABLE output
  ERROR_VARIABLE error)

if(NOT result STREQUAL "0")
  message(FATAL_ERROR "DIRK smoke test failed (${result}):\n${output}\n${error}")
endif()
if(NOT output MATCHES "l\\. it\\.: 2")
  message(FATAL_ERROR "DIRK did not perform both limited stages:\n${output}")
endif()
if(NOT output MATCHES "Large cell surrogate: diagonal")
  message(FATAL_ERROR "DIRK did not enable the surrogate:\n${output}")
endif()
if(output MATCHES "WARN: DIRK stage")
  message(FATAL_ERROR "Unexpected DIRK stage warning:\n${output}")
endif()
