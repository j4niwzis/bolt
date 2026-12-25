# Tests using googletest-modules (import gtest;), one executable per test file.
cme_declare_port(NAME googletest-modules PROVIDES GTest
  GITHUB_REPOSITORY j4niwzis/googletest-modules
  GIT_TAG 706920f1d230f0316d271466d8885735be3e300e
  LICENSE BSD-3-Clause
  SYSTEM NEVER
  TARGETS gtest_main)
cme_options(googletest-modules
  "BUILD_GMOCK OFF" "INSTALL_GTEST OFF" "gtest_build_modules ON"
  "gtest_build_tests OFF" "gtest_build_samples OFF")
cme_find_package(GTest REQUIRED)
foreach(gt IN ITEMS gtest gtest_main)
  if(TARGET ${gt})
    set_target_properties(${gt} PROPERTIES CXX_STANDARD 26)
    target_compile_features(${gt} PUBLIC cxx_std_26)
  endif()
endforeach()
if(TARGET GTest::gtest_main)
  set(bolt_gtest GTest::gtest_main)
else()
  set(bolt_gtest gtest_main)
endif()

function(bolt_tests directory)
  file(GLOB sources CONFIGURE_DEPENDS
    ${CMAKE_CURRENT_SOURCE_DIR}/${directory}/*.cc)
  foreach(source IN LISTS sources)
    get_filename_component(name ${source} NAME_WE)
    set(target bolt-${directory}-${name})
    add_executable(${target} ${source})
    target_compile_features(${target} PRIVATE cxx_std_26)
    target_link_libraries(${target} PRIVATE bolt::bolt ${bolt_gtest})
    add_test(NAME ${directory}/${name} COMMAND ${target})
  endforeach()
endfunction()

bolt_tests(bits)
bolt_tests(schema)
bolt_tests(ext)
bolt_tests(read)
