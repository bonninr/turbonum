cmake_minimum_required(VERSION 3.20)
project(turbonum LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Python 3.11 COMPONENTS Interpreter Development.Module NumPy REQUIRED)
if(NOT pybind11_DIR)
  execute_process(COMMAND ${Python_EXECUTABLE} -m pybind11 --cmakedir OUTPUT_VARIABLE pybind11_DIR
                  OUTPUT_STRIP_TRAILING_WHITESPACE)
endif()
find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(_core csrc/module.cpp csrc/pool.cpp csrc/kernels.cpp csrc/order.cpp csrc/lookup.cpp csrc/memory.cpp
                    csrc/routed.cpp csrc/vector.cpp)
target_link_libraries(_core PRIVATE Python::NumPy)
target_compile_definitions(_core PRIVATE NPY_NO_DEPRECATED_API=NPY_2_0_API_VERSION)
if(MSVC)
  target_compile_options(_core PRIVATE /W4 /wd4127)
else()
  target_compile_options(_core PRIVATE -Wall -Wextra -ffp-contract=off)  # a * b + c rounds twice, as in numpy
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64")
    set_source_files_properties(csrc/vector.cpp PROPERTIES COMPILE_OPTIONS "-O3;-mavx2;-mfma;-mbmi;-mbmi2;-mpopcnt")
  endif()
endif()
install(TARGETS _core DESTINATION turbonum)
