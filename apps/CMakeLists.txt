ignis_add_library(ignis_cli_args
  SOURCES ignis_cli/args.cpp
  PUBLIC_DEPS ignis_core ignis_backend)
target_include_directories(ignis_cli_args PUBLIC "${PROJECT_SOURCE_DIR}/apps")
add_executable(ignis_cli ignis_cli/main.cpp)
target_link_libraries(ignis_cli PRIVATE ignis_cli_args ignis_runtime ignis_models ignis_tokenizer ignis_synthetic
  ignis::nlohmann_json)
ignis_target_defaults(ignis_cli)
