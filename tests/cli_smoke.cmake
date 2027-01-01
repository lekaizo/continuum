# Drive the actual CLI through stdin, including invalid input and cancellation.
function(run_case name input)
    set(input_file "${CMAKE_CURRENT_BINARY_DIR}/cli_${name}.txt")
    file(WRITE "${input_file}" "${input}")
    execute_process(COMMAND "${CLI}" INPUT_FILE "${input_file}"
        OUTPUT_VARIABLE output ERROR_VARIABLE errors RESULT_VARIABLE status TIMEOUT 15)
    if(NOT status STREQUAL "0")
        message(FATAL_ERROR "CLI case ${name} failed: ${status}\n${errors}\n${output}")
    endif()
    foreach(expected IN LISTS ARGN)
        string(FIND "${output}" "${expected}" found)
        if(found EQUAL -1)
            message(FATAL_ERROR "CLI case ${name} missing '${expected}':\n${output}")
        endif()
    endforeach()
endfunction()

run_case(vector "99\n1\n3\n1 2\n1 2 3\n3\n1 1 1\n7\n0 1 0\n0\n0\n"
    "Enter an integer" "exactly 3 finite numbers" "Dot product = 6" "a x b = [-3, 0, 1]" "Goodbye!")
run_case(matrix "2\n2\n2\n4 7\n2 6\n1\n2\n3\n\n0\n0\n"
    "Determinant = 10" "Inverse (2 x 2)" "Numerical rank = 2")
run_case(sparse "3\n2\n2\n3\n0 1 2\n1 1 3\n1 1 4\n2 2 5\n1\n1 2\n4\n0\n0\n"
    "Invalid triplet" "Nonzeros: 2" "A * x = [7, 10]" "Row offsets = [0, 1, 2]")
run_case(example "5\n1\n5\n\n\n\n\n0\n0\n"
    "Solution x = [1, 2, 3]" "Status: Converged" "Residual norm")
run_case(cancel "2\nback\n0\n" "Returned to main menu" "Goodbye!")
run_case(eof "1\n" "End of input")
run_case(system "4\n1\n2\n2 1\n1 3\n4 7\n1\n0\n0\n"
    "Solution x = [1, 2]" "Residual norm")
run_case(singular "2\n2\n2\n1 2\n2 4\n1\n2\n3\n\n0\n0\n"
    "Determinant = 0" "Error: Singular matrix" "Numerical rank = 1")
run_case(eigen "6\n3\n4 0 2\n0 4 0\n0 0 1\n1\n3\n2\n5\n6\n7\n8\n9\n0\n0\n"
    "Eigenvalues (with multiplicity)" "Coefficients (descending): [1, -9, 24, -16]" "Geometric multiplicity (numerical): 2" "Numerically diagonalizable over C: yes" "P (eigenvectors in columns)" "Relative reconstruction residual")
