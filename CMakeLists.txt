cmake_minimum_required(VERSION 3.22)
project(numsim_tenscas_python LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

include(FetchContent)

# TensCAS: use local path for development, git for CI/packaging
set(BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(NUMSIM_TENSCAS_BUILD_PARSER ON CACHE BOOL "" FORCE)

set(NUMSIM_TENSCAS_SOURCE_DIR "" CACHE PATH
    "Local path to TensCAS source tree (leave empty to fetch from git)")
set(NUMSIM_TENSCAS_GIT_REPO "https://github.com/NumSim-Stack/NumSim-TensCAS.git" CACHE STRING
    "Git repository URL for TensCAS")
# Pinned to a TensCAS main commit; moves to the v1.0.0 tag once it exists.
set(NUMSIM_TENSCAS_GIT_TAG "6cebf4473aee00af40aab84039f41a03d777a155" CACHE STRING
    "Git commit/tag/branch for TensCAS")

if(NUMSIM_TENSCAS_SOURCE_DIR)
  FetchContent_Declare(numsim_tenscas SOURCE_DIR "${NUMSIM_TENSCAS_SOURCE_DIR}")
else()
  FetchContent_Declare(numsim_tenscas
    GIT_REPOSITORY "${NUMSIM_TENSCAS_GIT_REPO}"
    GIT_TAG "${NUMSIM_TENSCAS_GIT_TAG}"
  )
endif()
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
