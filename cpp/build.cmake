cmake_minimum_required(VERSION 3.19)
execute_process(COMMAND "${CMAKE_COMMAND}" -S "${CMAKE_CURRENT_LIST_DIR}" -B "${CMAKE_CURRENT_LIST_DIR}/build"
                -G Ninja -DCMAKE_BUILD_TYPE=Release COMMAND_ERROR_IS_FATAL ANY)
execute_process(COMMAND "${CMAKE_COMMAND}" --build "${CMAKE_CURRENT_LIST_DIR}/build" --parallel 2
                COMMAND_ERROR_IS_FATAL ANY)
