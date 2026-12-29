# The compiled part of wavefield, built when first imported (m00nny_utils.util.native_build). M00NNY_UTILS is the folder of
# the package m00nny_utils, whose device/ says how such an extension is put together.
cmake_minimum_required(VERSION 3.18)
project(Wavefield LANGUAGES CXX)
include("$ENV{M00NNY_UTILS}/device/extension.cmake")
m00nny_extension(_electrons PLAIN)
