cmake_minimum_required(VERSION 3.16)
project(Continuum VERSION 0.1.0 LANGUAGES CXX)

add_library(continuum src/Vector.cpp src/Matrix.cpp src/SparseMatrix.cpp src/LinearSolver.cpp)
target_include_directories(continuum PUBLIC include)
target_compile_features(continuum PUBLIC cxx_std_20)

include(CTest)
if(BUILD_TESTING)
    add_executable(vector_test tests/vector_test.cpp)
    target_link_libraries(vector_test PRIVATE continuum)
    add_test(NAME vector_test COMMAND vector_test)

    add_executable(matrix_test tests/matrix_test.cpp)
    target_link_libraries(matrix_test PRIVATE continuum)
    add_test(NAME matrix_test COMMAND matrix_test)

    add_executable(sparse_matrix_test tests/sparse_matrix_test.cpp)
    target_link_libraries(sparse_matrix_test PRIVATE continuum)
    add_test(NAME sparse_matrix_test COMMAND sparse_matrix_test)
    add_executable(linear_solver_test tests/linear_solver_test.cpp)
    target_link_libraries(linear_solver_test PRIVATE continuum)
    add_test(NAME linear_solver_test COMMAND linear_solver_test)
endif()
