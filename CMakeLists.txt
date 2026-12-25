cmake_minimum_required(VERSION 4.3.4 FATAL_ERROR)

include(${CMAKE_CURRENT_LIST_DIR}/cmake/import-std.cmake)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR AND NOT DEFINED CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 26)
  set(CMAKE_CXX_EXTENSIONS OFF)
endif()

project(bolt VERSION 0.1.0 LANGUAGES CXX)

option(BOLT_TESTS "Build bolt unit tests" ${PROJECT_IS_TOP_LEVEL})
option(BOLT_BENCH "Build bolt benchmarks" OFF)
option(BOLT_INSTALL "Install bolt and its CMake package" ${PROJECT_IS_TOP_LEVEL})

if(NOT COMMAND cme_find_package)
  set(CME_WITHOUT_PROVIDER ON)
  include(${CMAKE_CURRENT_LIST_DIR}/cmake/get_cme.cmake)
endif()

# Single shared -fconstexpr-steps value across splice, bolt, and consumers so
# CMake generates exactly one `std` module BMI for the whole build.
set(BOLT_CONSTEXPR_STEPS 300000000 CACHE STRING
  "clang's -fconstexpr-steps for bolt and what imports it")
if(NOT DEFINED SPLICE_CONSTEXPR_STEPS)
  set(SPLICE_CONSTEXPR_STEPS ${BOLT_CONSTEXPR_STEPS} CACHE STRING
    "clang's -fconstexpr-steps for splice, matching bolt")
endif()

# Dependencies: Boost.PFR (as C++ module) and splice (for spl::variant).
cme_find_package(Boost COMPONENTS pfr[modules] REQUIRED)

set(bolt_splice_tag 477464d7aa200fec2aebce5daed40a6dbcbb07b1)
if(NOT TARGET spl::splice AND NOT TARGET splice)
  cme_declare_port(NAME splice PROVIDES splice
    GITHUB_REPOSITORY j4niwzis/splice
    GIT_TAG ${bolt_splice_tag}
    VERSION 0.4
    LICENSE GPL-3.0-only
    TARGETS spl::splice)
  cme_options(splice "SPLICE_TESTS OFF" "SPLICE_INSTALL OFF")
  cme_find_package(splice 0.4 REQUIRED)
endif()
if(TARGET spl::splice)
  set(bolt_splice_target spl::splice)
else()
  set(bolt_splice_target splice)
endif()

add_library(bolt STATIC)
add_library(bolt::bolt ALIAS bolt)
target_sources(bolt
  PRIVATE src/simd.cc
  PUBLIC FILE_SET CXX_MODULES BASE_DIRS src
    FILES src/bits.cc src/schema.cc src/write.cc src/read.cc src/bolt.cc)
target_compile_features(bolt PUBLIC cxx_std_26)
# Do NOT duplicate -fconstexpr-steps on bolt when splice already carries it as a
# PUBLIC compile option — identical flags twice form a distinct flag string and
# force CMake to synthesize a second std.pcm.
target_link_libraries(bolt PUBLIC
  $<BUILD_INTERFACE:Boost::pfr>
  $<BUILD_INTERFACE:${bolt_splice_target}>)

# ---- Port declaration for cmake-everywhere ---------------------------------
set(bolt_revision main)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/.git")
  find_package(Git QUIET)
  if(GIT_EXECUTABLE)
    execute_process(
      COMMAND "${GIT_EXECUTABLE}" -C "${CMAKE_CURRENT_SOURCE_DIR}" rev-parse HEAD
      OUTPUT_VARIABLE bolt_head OUTPUT_STRIP_TRAILING_WHITESPACE
      ERROR_QUIET RESULT_VARIABLE bolt_told)
    if(bolt_told EQUAL 0 AND bolt_head MATCHES "^[0-9a-f]+$")
      set(bolt_revision "${bolt_head}")
    endif()
  endif()
endif()
if(COMMAND cme_declare_port)
  cme_declare_port(
    NAME bolt
    PROVIDES bolt
    VERSION ${PROJECT_VERSION}
    GITHUB_REPOSITORY j4niwzis/bolt
    GIT_TAG ${bolt_revision}
    LICENSE AGPL-3.0-only
    DEPENDS "boost-pfr[modules]" "splice"
    TARGETS bolt::bolt)
endif()

# ---- Installation & CMake package config -----------------------------------
if(BOLT_INSTALL)
  include(GNUInstallDirs)
  include(CMakePackageConfigHelpers)

  install(TARGETS bolt
    EXPORT boltTargets
    FILE_SET CXX_MODULES DESTINATION ${CMAKE_INSTALL_LIBDIR}/bolt/modules
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
  install(EXPORT boltTargets
    NAMESPACE bolt::
    CXX_MODULES_DIRECTORY modules
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/bolt)

  set(bolt_config
    "include(CMakeFindDependencyMacro)\n"
    "if(NOT DEFINED CMAKE_CXX_STANDARD)\n"
    "  set(CMAKE_CXX_STANDARD 26)\n"
    "endif()\n"
    "if(COMMAND cme_find_package)\n"
    "  cme_find_package(Boost COMPONENTS pfr[modules] REQUIRED)\n"
    "  if(NOT TARGET spl::splice AND NOT TARGET splice)\n"
    "    cme_declare_port(NAME splice PROVIDES splice\n"
    "      GITHUB_REPOSITORY j4niwzis/splice\n"
    "      GIT_TAG ${bolt_splice_tag}\n"
    "      VERSION 0.4\n"
    "      LICENSE GPL-3.0-only\n"
    "      TARGETS spl::splice)\n"
    "    cme_options(splice \"SPLICE_TESTS OFF\" \"SPLICE_INSTALL OFF\")\n"
    "    cme_find_package(splice 0.4 REQUIRED)\n"
    "  endif()\n"
    "else()\n"
    "  find_dependency(Boost COMPONENTS pfr)\n"
    "  find_dependency(splice)\n"
    "endif()\n"
    "if(TARGET spl::splice)\n"
    "  set(_bolt_splice_tgt spl::splice)\n"
    "else()\n"
    "  set(_bolt_splice_tgt splice)\n"
    "endif()\n"
    "include(\"\${CMAKE_CURRENT_LIST_DIR}/boltTargets.cmake\")\n"
    "set_property(TARGET bolt::bolt APPEND PROPERTY INTERFACE_LINK_LIBRARIES Boost::pfr \${_bolt_splice_tgt})\n"
    "set_property(TARGET bolt::bolt APPEND PROPERTY IMPORTED_CXX_MODULES_LINK_LIBRARIES Boost::pfr \${_bolt_splice_tgt})\n"
    "unset(_bolt_splice_tgt)\n"
  )
  string(CONCAT bolt_config_str ${bolt_config})
  file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/boltConfig.cmake" "${bolt_config_str}")
  write_basic_package_version_file("${CMAKE_CURRENT_BINARY_DIR}/boltConfigVersion.cmake"
    VERSION ${PROJECT_VERSION} COMPATIBILITY SameMinorVersion)
  install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/boltConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/boltConfigVersion.cmake"
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/bolt)
endif()

if(BOLT_TESTS)
  enable_testing()
  add_subdirectory(test)
endif()

if(BOLT_BENCH)
  enable_language(ASM)
  add_executable(bolt-bench bench/bolt_bench.cc)
  target_compile_features(bolt-bench PRIVATE cxx_std_26)
  target_link_libraries(bolt-bench PRIVATE bolt::bolt)

  add_executable(bolt-pipeline-inline-bench bench/pipeline_inline_bench.cc)
  target_compile_features(bolt-pipeline-inline-bench PRIVATE cxx_std_26)
  target_link_libraries(bolt-pipeline-inline-bench PRIVATE bolt::bolt)

  add_executable(bolt-pull-bench bench/pull_mechanisms_bench.cc bench/fcontext_x86_64.S)
  target_compile_features(bolt-pull-bench PRIVATE cxx_std_26)
  target_link_libraries(bolt-pull-bench PRIVATE bolt::bolt)

  add_executable(bolt-pull-zeroalloc-bench bench/pull_zero_alloc_bench.cc bench/fcontext_x86_64.S)
  target_compile_features(bolt-pull-zeroalloc-bench PRIVATE cxx_std_26)
  target_link_libraries(bolt-pull-zeroalloc-bench PRIVATE bolt::bolt)

  if(EXISTS "/usr/lib/x86_64-linux-gnu/libzstd.so.1")
    add_executable(bolt-pipeline-bench bench/pipeline_bench.cc)
    target_compile_features(bolt-pipeline-bench PRIVATE cxx_std_26)
    target_link_libraries(bolt-pipeline-bench PRIVATE bolt::bolt /usr/lib/x86_64-linux-gnu/libzstd.so.1)
  endif()
endif()
