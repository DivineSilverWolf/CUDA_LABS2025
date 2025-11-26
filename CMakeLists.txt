cmake_minimum_required(VERSION 4.0)


set(CMAKE_CUDA_COMPILER "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.6/bin/nvcc.exe")

# разрешаем неподдерживаемый компилятор
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --allow-unsupported-compiler")

# RTX 3070 -> sm_86
set(CMAKE_CUDA_ARCHITECTURES 86)

project(untitled LANGUAGES CUDA CXX)

set(CMAKE_CUDA_STANDARD 20)

add_executable(untitled lab2_filters.cu)
#add_executable(untitled lab1_main.cu)
#add_executable(untitled lab1_device.cu)

set_target_properties(untitled PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON
)
