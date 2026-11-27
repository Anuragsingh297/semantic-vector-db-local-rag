cmake_minimum_required(VERSION 3.16)
project(SemanticVectorDB LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_executable(vectordb_bench src/benchmark.cpp)
target_include_directories(vectordb_bench PRIVATE include)
target_compile_options(vectordb_bench PRIVATE -O3 -Wall -Wextra)
