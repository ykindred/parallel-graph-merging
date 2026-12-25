# Formal runs bind every native artifact to the source checkout used to link it.
function(pgim_record_binaries)
  find_package(Git QUIET)
  set(revision unavailable)
  set(clean false)
  if(Git_FOUND)
    execute_process(COMMAND "${GIT_EXECUTABLE}" rev-parse HEAD
      WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" OUTPUT_VARIABLE revision
      RESULT_VARIABLE has_revision OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
    execute_process(COMMAND "${GIT_EXECUTABLE}" status --porcelain --untracked-files=no
      WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" OUTPUT_VARIABLE changes
      RESULT_VARIABLE has_status OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
    if(has_revision EQUAL 0 AND has_status EQUAL 0 AND NOT changes)
      set(clean true)
    endif()
  endif()
  set(diagnostic false)
  if(GGM_FORMAL_DIAGNOSTICS)
    set(diagnostic true)
  endif()
  set(stamp "${CMAKE_CURRENT_BINARY_DIR}/pgim-checkout.txt")
  file(CONFIGURE OUTPUT "${stamp}" CONTENT "@revision@\n@clean@\n@diagnostic@\n" @ONLY)
  get_property(targets DIRECTORY PROPERTY BUILDSYSTEM_TARGETS)
  foreach(target IN LISTS targets)
    get_target_property(kind "${target}" TYPE)
    if(target MATCHES "^ggm_" AND (kind STREQUAL "EXECUTABLE" OR kind STREQUAL "SHARED_LIBRARY"))
      set_property(TARGET "${target}" APPEND PROPERTY LINK_DEPENDS "${stamp}")
      add_custom_command(TARGET "${target}" POST_BUILD
        COMMAND "${CMAKE_COMMAND}" "-DARTIFACT=$<TARGET_FILE:${target}>"
          "-DREVISION=${revision}" "-DCLEAN=${clean}" "-DDIAGNOSTIC=${diagnostic}"
          "-DCOMPILER=${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}"
          -P "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/WriteBinaryRecord.cmake" VERBATIM)
    endif()
  endforeach()
endfunction()
