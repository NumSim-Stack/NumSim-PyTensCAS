cmake_minimum_required(VERSION 3.25)
project(numsim_tenscas_python LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

include(FetchContent)

# TensCAS: the extern/tenscas submodule, or a local checkout for development.
set(BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(NUMSIM_TENSCAS_BUILD_PARSER ON CACHE BOOL "" FORCE)

set(NUMSIM_TENSCAS_SOURCE_DIR "" CACHE PATH
    "Local path to TensCAS source tree (leave empty to use extern/tenscas)")

# The submodule commit is the TensCAS pin; it moves to the v1.0.0 tag commit once that exists.
if(NUMSIM_TENSCAS_SOURCE_DIR)
  set(NUMSIM_TENSCAS_USED_DIR "${NUMSIM_TENSCAS_SOURCE_DIR}")
else()
  set(NUMSIM_TENSCAS_USED_DIR "${CMAKE_CURRENT_SOURCE_DIR}/extern/tenscas")
  if(NOT EXISTS "${NUMSIM_TENSCAS_USED_DIR}/CMakeLists.txt")
    message(FATAL_ERROR
      "TensCAS sources not found in ${NUMSIM_TENSCAS_USED_DIR}. "
      "Run `git submodule update --init` in the repository root.")
  endif()
endif()
message(STATUS "Using TensCAS sources: ${NUMSIM_TENSCAS_USED_DIR}")
FetchContent_Declare(numsim_tenscas SOURCE_DIR "${NUMSIM_TENSCAS_USED_DIR}")
FetchContent_MakeAvailable(numsim_tenscas)

# pybind11
FetchContent_Declare(pybind11
  GIT_REPOSITORY https://github.com/pybind/pybind11.git
  GIT_TAG v2.13.6
)
FetchContent_MakeAvailable(pybind11)

pybind11_add_module(_core NO_EXTRAS
  src/module.cpp
  src/bind_errors.cpp
  src/bind_parser.cpp
  src/bind_scalar.cpp
  src/bind_tensor.cpp
  src/bind_tensor_to_scalar.cpp
  src/bind_cross_domain.cpp
)
target_link_libraries(_core PRIVATE NumSim_TensCAS_Parser NumSim_TensCAS)
target_include_directories(_core PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)

# MSVC-specific: silence C4251 warnings from pybind11/STL
if(MSVC)
  target_compile_options(_core PRIVATE /W3 /wd4251)
endif()

# Only the "python" component goes into the wheel, so no dependency's install
# rules (PEGTL below CMake 3.28) reach site-packages.
install(TARGETS _core DESTINATION numsim_tenscas COMPONENT python)
# The public API manifest of the TensCAS sources the module was built from.
set(NUMSIM_TENSCAS_PUBLIC_API "${numsim_tenscas_SOURCE_DIR}/docs/public_api.json")
if(EXISTS "${NUMSIM_TENSCAS_PUBLIC_API}")
  install(FILES "${NUMSIM_TENSCAS_PUBLIC_API}" DESTINATION numsim_tenscas
          COMPONENT python)
else()
  message(STATUS "Not installing public_api.json: no ${NUMSIM_TENSCAS_PUBLIC_API}")
endif()
