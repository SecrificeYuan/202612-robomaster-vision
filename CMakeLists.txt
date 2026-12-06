cmake_minimum_required(VERSION 3.16)
project(outpost_estimation LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT DEFINED OpenCV_DIR AND EXISTS "C:/Users/Owner/.local/opencv-4.10.0/opencv/build/OpenCVConfig.cmake")
    set(OpenCV_DIR "C:/Users/Owner/.local/opencv-4.10.0/opencv/build" CACHE PATH "Path to OpenCVConfig.cmake")
endif()

find_package(OpenCV REQUIRED)

add_executable(outpost_tracker
    src/main.cpp
    src/detector_pnp.cpp
    src/rotation_estimator.cpp
)

target_include_directories(outpost_tracker PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(outpost_tracker PRIVATE
    ${OpenCV_LIBS}
)

if(MSVC)
    target_compile_options(outpost_tracker PRIVATE /W4 /utf-8)
    # Copy runtime OpenCV DLLs next to the executable if present
    set(_ocv_bin_dir "C:/Users/Owner/.local/opencv-4.10.0/opencv/build/x64/vc16/bin")
    if(EXISTS "${_ocv_bin_dir}/opencv_world4100.dll")
        add_custom_command(TARGET outpost_tracker POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                $<$<CONFIG:Debug>:${_ocv_bin_dir}/opencv_world4100d.dll>
                $<$<NOT:$<CONFIG:Debug>>:${_ocv_bin_dir}/opencv_world4100.dll>
                "${_ocv_bin_dir}/opencv_videoio_ffmpeg4100_64.dll"
                "${_ocv_bin_dir}/opencv_videoio_msmf4100_64.dll"
                $<TARGET_FILE_DIR:outpost_tracker>
        )
    endif()
else()
    target_compile_options(outpost_tracker PRIVATE -Wall -Wextra -Wpedantic)
endif()
