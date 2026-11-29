cmake_minimum_required(VERSION 3.22.1)
project(vexora_whisper)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# whisper.cpp lives next to this file:  app/src/main/cpp/whisper.cpp/
set(WHISPER_DIR ${CMAKE_CURRENT_SOURCE_DIR}/whisper.cpp)

set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(WHISPER_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(WHISPER_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(WHISPER_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
set(GGML_NATIVE OFF CACHE BOOL "" FORCE)   # cross-compiling: do not tune for the build machine

add_subdirectory(${WHISPER_DIR} whisper_build)

add_library(vexora_whisper SHARED whisper_jni.cpp)

target_include_directories(vexora_whisper PRIVATE
        ${WHISPER_DIR}/include
        ${WHISPER_DIR}/ggml/include)

target_link_libraries(vexora_whisper whisper log android)

# Smaller and faster release build
if (CMAKE_BUILD_TYPE STREQUAL "Release")
    target_compile_options(vexora_whisper PRIVATE -O3 -ffunction-sections -fdata-sections)
    target_link_options(vexora_whisper PRIVATE -Wl,--gc-sections -Wl,-z,max-page-size=16384)
endif ()
