include(GoogleTest)

configure_file(golden/tiny-llama/tensors.f32 tensors.f32 COPYONLY)
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/empty.f32" "")

add_executable(hie-unit-tests
  unit/arena_test.cpp
  unit/build_info_test.cpp
  unit/gguf_test.cpp
  unit/mapped_file_test.cpp
  unit/tensor_view_test.cpp
  unit/vocabulary_test.cpp)
target_link_libraries(hie-unit-tests PRIVATE hie::hie GTest::gtest_main)

hie_configure_target(hie-unit-tests)

gtest_discover_tests(hie-unit-tests DISCOVERY_MODE PRE_TEST)
