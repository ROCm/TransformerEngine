# Copyright (c) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

cmake_minimum_required(VERSION 3.21)
set(CMAKE_CXX_STANDARD 20)
project(ck_fused_attn LANGUAGES HIP CXX)

if(NOT Python_EXECUTABLE)
  find_package(Python COMPONENTS Interpreter QUIET)
  if (NOT Python_EXECUTABLE)
    message(FATAL_ERROR "Python interpreter not found. Please install Python and ensure it is on the PATH.")
  endif()
endif()

set(AITER_MHA_INSTALL_DIR "${CMAKE_INSTALL_PREFIX}/transformer_engine/lib")

set(__QOLA_DIR "${CMAKE_CURRENT_LIST_DIR}/../../../3rdparty/QoLA")
if (DEFINED ENV{NVTE_QOLA_DIR} AND NOT $ENV{NVTE_QOLA_DIR} STREQUAL "")
  set(__QOLA_DIR $ENV{NVTE_QOLA_DIR})
  message(STATUS "Using QoLA from NVTE_QOLA_DIR=${__QOLA_DIR}.")
endif()

# Select between using QoLA managed AITER source tree (default) or side loaded
# one and skip checkout and patching in the latter case. In the former case
# resolve the manifest-pinned AITER commit (defines AITER_SHA) and bring the
# QoLA-managed AITER source tree to that commit before any consumer reads it.
set(__QOLA_MANIFEST "${CMAKE_CURRENT_LIST_DIR}/qola_manifest.toml")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${__QOLA_MANIFEST}")
if (DEFINED ENV{NVTE_AITER_SOURCE_DIR} AND NOT $ENV{NVTE_AITER_SOURCE_DIR} STREQUAL "")
  set(__AITER_SOURCE_DIR $ENV{NVTE_AITER_SOURCE_DIR})
  message(STATUS "Using AITER source from NVTE_AITER_SOURCE_DIR=${__AITER_SOURCE_DIR}. Disable AITER checkout.")
else()
  set(__AITER_SOURCE_DIR "${CMAKE_CURRENT_BINARY_DIR}/qola/third_party/aiter")
  file(STRINGS "${__QOLA_MANIFEST}" __AITER_COMMIT_LINES
      REGEX "^[ \t]*aiter_commit[ \t]*=[ \t]*\"[^\"]+\"")
  list(LENGTH __AITER_COMMIT_LINES __AITER_COMMIT_COUNT)
  if(NOT __AITER_COMMIT_COUNT EQUAL 1)
    message(FATAL_ERROR
            "Expected exactly one 'aiter_commit = \"...\"' line in "
            "${__QOLA_MANIFEST}, found ${__AITER_COMMIT_COUNT}.")
  endif()
  list(GET __AITER_COMMIT_LINES 0 __AITER_COMMIT_LINE)
  string(REGEX MATCH "\"([^\"]+)\"" _UNUSED "${__AITER_COMMIT_LINE}")
  set(AITER_SHA "${CMAKE_MATCH_1}")
  if("${AITER_SHA}" STREQUAL "")
    message(FATAL_ERROR
            "Failed to parse 'aiter_commit = \"...\"' line in ${__QOLA_MANIFEST}.")
  endif()
  execute_process(
    COMMAND sh -c
      "PYTHONPATH=\"${__QOLA_DIR}:$PYTHONPATH\" '${Python_EXECUTABLE}' -m qola.cli checkout \
--manifest '${__QOLA_MANIFEST}' \
--aiter-root '${__AITER_SOURCE_DIR}'"
    RESULT_VARIABLE AITER_CHECKOUT_RESULT
    OUTPUT_VARIABLE AITER_CHECKOUT_OUTPUT
    ERROR_VARIABLE AITER_CHECKOUT_ERROR
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_STRIP_TRAILING_WHITESPACE
  )
  if(NOT AITER_CHECKOUT_RESULT EQUAL 0)
    message(FATAL_ERROR
            "Failed to sync AITER source tree at ${__AITER_SOURCE_DIR} to "
            "manifest-pinned commit ${AITER_SHA}.\n"
            "${AITER_CHECKOUT_OUTPUT}\n${AITER_CHECKOUT_ERROR}")
  endif()
  message(STATUS "[AITER] Synced ${__AITER_SOURCE_DIR} to ${AITER_SHA}")
endif()

set(__CK_SOURCE_DIR "${__AITER_SOURCE_DIR}/3rdparty/composable_kernel")
set(CK_INCLUDE_DIR "${__CK_SOURCE_DIR}/include")
set(AITER_INCLUDE_DIR "${__AITER_SOURCE_DIR}/csrc/include")

# Sanity-check the resolved include directories now that `qola checkout` has
# materialized the AITER tree.
message(STATUS "ck_include_dir: ${CK_INCLUDE_DIR}")
if(NOT EXISTS "${CK_INCLUDE_DIR}")
  message(FATAL_ERROR
          "Could not find CK API at ${CK_INCLUDE_DIR}. "
          "Re-run the build to let `qola checkout` clone AITER and its "
          "composable_kernel submodule.")
endif()

message(STATUS "aiter_include_dir: ${AITER_INCLUDE_DIR}")
if(NOT EXISTS "${AITER_INCLUDE_DIR}")
  message(FATAL_ERROR
          "Could not find AITER API at ${AITER_INCLUDE_DIR}. "
          "Re-run the build to let `qola checkout` clone AITER.")
endif()

# AITER API validation
execute_process(
  COMMAND ${Python_EXECUTABLE} ${CMAKE_CURRENT_LIST_DIR}/check_aiter_mha_args.py
          --mode both
          --te-dir "${CMAKE_CURRENT_LIST_DIR}/../../.."
          --aiter-root "${__AITER_SOURCE_DIR}"
  RESULT_VARIABLE AITER_ARG_CHECK_RESULT
  OUTPUT_VARIABLE AITER_ARG_CHECK_OUTPUT
  ERROR_VARIABLE AITER_ARG_CHECK_ERROR
  OUTPUT_STRIP_TRAILING_WHITESPACE
  ERROR_STRIP_TRAILING_WHITESPACE
)
if(NOT AITER_ARG_CHECK_RESULT EQUAL 0)
  message(FATAL_ERROR
          "AITER API validation failed in check_aiter_mha_args.py.\n"
          "${AITER_ARG_CHECK_OUTPUT}\n${AITER_ARG_CHECK_ERROR}")
endif()
message(STATUS "AITER API validation passed via check_aiter_mha_args.py")

# Build FAMILIES. Every GPU arch in CMAKE_HIP_ARCHITECTURES gets its own
# QoLA/CK-JIT invocation -- except archs that are only ISA *variants* of one
# another (same CK/AITER kernel sources, same compile flags, differing only in
# which code object the loader will accept). Those are folded into ONE family
# build: a single invocation whose --gpu-archs is the family's full member.
#
# gfx1250-strict is the gfx1250 A0-silicon ISA variant of gfx1250 family.
set(__ARCH_FAMILIES)
set(__AITER_MHA_LIBS)     # all "te_<family>_libmha_{fwd,bwd}.so" names
set(__ARCH_SPECS)         # all "<runtime arch string>:<namespace>", for the generated fill source
foreach(arch IN LISTS CMAKE_HIP_ARCHITECTURES)
  # Target-ID feature suffixes ("gfx90a:xnack+") are not supported here. They
  # can arrive verbatim (build_tools/rocm_utils.cmake passes NVTE_ROCM_ARCH
  # through unchanged), but AITER's validate_and_update_archs() rejects such
  # tokens outright, the runtime dispatch key is gcnArchName truncated at ':'
  # (a row keyed "gfx90a:xnack+" could never match), and ':' is the rpath list
  # separator ($ORIGIN below). Fail once, here, at configure time.
  if(arch MATCHES ":")
    message(FATAL_ERROR
            "[AITER-BUILD] CMAKE_HIP_ARCHITECTURES entry '${arch}' carries a "
            "target-ID feature suffix (':...'). ck_fused_attn builds plain arch "
            "names only.")
  endif()
  string(REGEX REPLACE "-strict$" "" family "${arch}")
  string(MAKE_C_IDENTIFIER "${family}" family_token)
  if(NOT family IN_LIST __ARCH_FAMILIES)
    list(APPEND __ARCH_FAMILIES "${family}")
    list(APPEND __AITER_MHA_LIBS "te_${family_token}_libmha_fwd.so" "te_${family_token}_libmha_bwd.so")
    # The family name is itself always compiled as a member (even if it is not in
    # CMAKE_HIP_ARCHITECTURES): AITER's hand-authored ASM blobs live in
    # hsa/<family>/ and QoLA only defines AITER_EMBEDDED_HSA_HEADER when such a
    # directory exists for some member -- a build containing only a variant
    # (e.g. gfx1250-strict alone) has no hsa/gfx1250-strict/ dir, gets no
    # embedded-HSA header, and fails to compile (AiterAsmKernel undefined).
    set(__FAMILY_MEMBERS_${family_token} "${family}")
    list(APPEND __ARCH_SPECS "${family}:te_${family_token}")
  endif()
  if(NOT arch IN_LIST __FAMILY_MEMBERS_${family_token})
    list(APPEND __FAMILY_MEMBERS_${family_token} "${arch}")
    list(APPEND __ARCH_SPECS "${arch}:te_${family_token}")
  endif()
endforeach()

if(NOT "$ENV{NVTE_CK_JIT}" STREQUAL "0")
  set(__USE_CK_JIT TRUE)

  if(DEFINED ENV{NVTE_CK_JIT_DIR})
    set(__CK_JIT_SOURCE_DIR $ENV{NVTE_CK_JIT_DIR})
  else()
    set(__CK_JIT_SOURCE_DIR "${CMAKE_CURRENT_LIST_DIR}/../../../3rdparty/ck_jit")
  endif()
  # ck_jit_build.py installs the CK and AITER headers into the sidecar only
  # when missing, so after a QoLA patch change the runtime would compile
  # blobs against the old ones. The sidecar is shared by all families (same
  # AITER tree), so clear it ONCE before the loop, not per family.
  file(REMOVE_RECURSE "${AITER_MHA_INSTALL_DIR}/ck_jit/3rdparty" "${AITER_MHA_INSTALL_DIR}/ck_jit/csrc")
  set(__CK_JIT_FAMILY_MANIFESTS)
else()
  set(__USE_CK_JIT FALSE)
endif()

list(JOIN CMAKE_HIP_ARCHITECTURES ";" GPU_ARCHS_STR)
message(STATUS "[AITER-BUILD] Building AITER kernels for ${GPU_ARCHS_STR} via QoLA with CK-JIT=${__USE_CK_JIT}.")

set(__QOLA_INCLUDE_DIR) # the first family's exported headers (see below)
foreach(family IN LISTS __ARCH_FAMILIES)
  # Sequential by construction (a plain foreach() of blocking
  # execute_process() calls, no job pool / background execution): QoLA writes
  # its generated qola_config.h to one fixed path inside its own package
  # location, and CK-JIT installs manifest into the same sidecar.
  string(MAKE_C_IDENTIFIER "${family}" family_token)
  set(family_ns "te_${family_token}")
  # One semicolon-joined string: the arch-list syntax shared by CK-JIT's
  # --gpu-archs, qola.cli's --arch and AITER's $GPU_ARCHS. Quoted below so
  # CMake passes it as a single argument.
  list(JOIN __FAMILY_MEMBERS_${family_token} ";" family_members_str)

  # The ONE checked-in manifest is used as-is for every family; the only
  # per-family inputs are on the command line: --namespace te_<family>
  if(__USE_CK_JIT)
    set(__family_ck_jit_dir "${CMAKE_CURRENT_BINARY_DIR}/ck_jit/${family_token}")
    set(__family_qola_dir "${__family_ck_jit_dir}/qola")
    execute_process(
      COMMAND ${Python_EXECUTABLE} "${__CK_JIT_SOURCE_DIR}/ck_jit_build.py" full
          --with-qola
          --qola-dir ${__QOLA_DIR}
          --qola-manifest ${__QOLA_MANIFEST}
          --qola-output "${__family_qola_dir}"
          "--qola-arg=--namespace=${family_ns}"
          --gpu-archs "${family_members_str}"
          --aiter-dir ${__AITER_SOURCE_DIR}
          --tmp-dir "${__family_ck_jit_dir}"
          --install-dir ${AITER_MHA_INSTALL_DIR}
          --jit-name "te_ck_jit"
      RESULT_VARIABLE CKJIT_BUILD_RESULT
    )
    if(NOT CKJIT_BUILD_RESULT EQUAL 0)
      message(FATAL_ERROR "[AITER-BUILD] CK-JIT build failed for ${family_members_str}.")
    endif()
    # ck_jit_build.py (re)writes the sidecar's ck_jit_manifest.json for this
    # family only; set it aside and merge all of them after the loop.
    set(__family_ck_jit_manifest "${CMAKE_CURRENT_BINARY_DIR}/ck_jit_manifest_${family_token}.json")
    file(RENAME "${AITER_MHA_INSTALL_DIR}/ck_jit/ck_jit_manifest.json" "${__family_ck_jit_manifest}")
    list(APPEND __CK_JIT_FAMILY_MANIFESTS "${__family_ck_jit_manifest}")
  else()
    # Sequential for the same qola_config.h reason as the CK-JIT branch above.
    set(__family_qola_dir "${CMAKE_CURRENT_BINARY_DIR}/qola/${family_token}")
    execute_process(
      COMMAND ${CMAKE_COMMAND} -E env "PYTHONPATH=${__QOLA_DIR}:$ENV{PYTHONPATH}"
              ${Python_EXECUTABLE} -m qola.cli build
              --manifest ${__QOLA_MANIFEST}
              --aiter-root ${__AITER_SOURCE_DIR}
              --output-dir ${__family_qola_dir}
              --arch "${family_members_str}"
              --namespace "${family_ns}"
              --skip-checkout
      RESULT_VARIABLE QOLA_BUILD_RESULT
    )
    if(NOT QOLA_BUILD_RESULT EQUAL 0)
      message(FATAL_ERROR "[AITER-BUILD] QoLA build failed for ${family_members_str}.")
    endif()
    file(COPY "${__family_qola_dir}/lib/te_${family_token}_libmha_fwd.so"
              "${__family_qola_dir}/lib/te_${family_token}_libmha_bwd.so"
        DESTINATION "${AITER_MHA_INSTALL_DIR}"
    )
  endif()

  # One QoLA include dir for all families -- the first family's. Every family
  # exports verbatim copies of qola/cpp_itfs/ headers plus a qola_config.h
  # that holds nothing but a GUARDED default for QOLA_NAMESPACE. TE never
  # relies on that default: the generated fill source defines QOLA_NAMESPACE before
  # every include, so which family's copy is on the path is immaterial.
  if(NOT __QOLA_INCLUDE_DIR)
    set(__QOLA_INCLUDE_DIR "${__family_qola_dir}/include")
  endif()
endforeach()

if(__USE_CK_JIT)
  execute_process(
    COMMAND ${Python_EXECUTABLE} "${__CK_JIT_SOURCE_DIR}/ck_jit_merge_manifests.py"
            --output "${AITER_MHA_INSTALL_DIR}/ck_jit/ck_jit_manifest.json"
            ${__CK_JIT_FAMILY_MANIFESTS}
    RESULT_VARIABLE __CK_JIT_MERGE_RESULT
  )
  if(NOT __CK_JIT_MERGE_RESULT EQUAL 0)
    message(FATAL_ERROR "[AITER-BUILD] merging the per-family ck_jit_manifest.json files failed.")
  endif()
endif()

# Generate the per-arch dispatch source arch_dispatch_fill.cpp into the build
# dir -- one namespace-declaration block per arch family -- regenerated
# from CMAKE_HIP_ARCHITECTURES at every configure, like the rest of this
# file's per-arch work, and compiled as part of ck_fused_attn below.
set(__ARCH_DISPATCH_GEN "${CMAKE_CURRENT_LIST_DIR}/generate_arch_dispatch.py")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${__ARCH_DISPATCH_GEN}")
set(__ARCH_SPEC_FLAGS)
foreach(spec IN LISTS __ARCH_SPECS)
  list(APPEND __ARCH_SPEC_FLAGS --arch "${spec}")
endforeach()

set(__ARCH_DISPATCH_GENERATED_SOURCE "${CMAKE_CURRENT_BINARY_DIR}/arch_dispatch_fill.cpp")
execute_process(
  COMMAND ${Python_EXECUTABLE} ${__ARCH_DISPATCH_GEN} ${__ARCH_SPEC_FLAGS}
          --output "${__ARCH_DISPATCH_GENERATED_SOURCE}"
  RESULT_VARIABLE __DISPATCH_GEN_RESULT
)
if(NOT __DISPATCH_GEN_RESULT EQUAL 0)
  message(FATAL_ERROR "[AITER-BUILD] generate_arch_dispatch.py failed.")
endif()
set_source_files_properties("${__ARCH_DISPATCH_GENERATED_SOURCE}" PROPERTIES GENERATED TRUE)

set(ck_fused_attn_SOURCES)
list(APPEND ck_fused_attn_SOURCES
       src/arch_dispatch/dispatch.cpp
       ${__ARCH_DISPATCH_GENERATED_SOURCE}
       src/ck_fused_attn_fwd.cpp
       src/ck_fused_attn_bwd.cpp
       src/ck_fused_attn_utils.cpp
       src/ck_fused_attn_smallseq.cpp)

message(STATUS "Found the following fused attention files:")
foreach(file ${ck_fused_attn_SOURCES})
  message(STATUS " ${file}")
endforeach()

add_library(ck_fused_attn SHARED ${ck_fused_attn_SOURCES})
set(CK_FUSED_ATTN_COMPILE_OPTIONS)
#-Wno-unknown-warning-option is to suppress warning about -Wlifetime-safety-lifetimebound-violation
#pragma in CK headers which is not supported by the compiler used to build TE.
# -DFA_WITH_NATIVE_SPLITKV / -DFA_WITH_SINK MUST match the libmha_fwd `flags_extra_cc` in
# qola_manifest.toml: the QoLA headers declare the optional entry points under the same macros,
# and the generated arch_dispatch_fill.cpp assigns them. A mismatch fails loudly (undefined
# symbol at link, or a compile error in the generated fill source), never silently.
list(APPEND CK_FUSED_ATTN_COMPILE_OPTIONS
    -DCK_TILE_FLOAT_TO_BFLOAT16_DEFAULT=${CK_FUSED_ATTN_FLOAT_TO_BFLOAT16_DEFAULT}
    -DENABLE_CK=1 -DFA_WITH_NATIVE_SPLITKV=1 -DFA_WITH_SINK=1 -Wno-unused-value -Wno-unknown-warning-option)

target_include_directories(ck_fused_attn PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_include_directories(ck_fused_attn PRIVATE ${CK_INCLUDE_DIR} ${__CK_SOURCE_DIR}/example/ck_tile/01_fmha)
target_include_directories(ck_fused_attn PRIVATE ${AITER_INCLUDE_DIR})
target_include_directories(ck_fused_attn PRIVATE ${__QOLA_INCLUDE_DIR})
target_include_directories(ck_fused_attn PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/small_seq_kernels")
target_include_directories(ck_fused_attn PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/arch_dispatch")

find_package(hip)
list(TRANSFORM __AITER_MHA_LIBS PREPEND "${AITER_MHA_INSTALL_DIR}/")
list(APPEND ck_fused_attn_LINKER_LIBS hip::host hip::device roctx64 ${__AITER_MHA_LIBS})
target_link_libraries(ck_fused_attn PUBLIC ${ck_fused_attn_LINKER_LIBS})
target_compile_options(ck_fused_attn PRIVATE ${CK_FUSED_ATTN_COMPILE_OPTIONS})
te_set_rocm_rpath(ck_fused_attn "$ORIGIN")

install(TARGETS ck_fused_attn DESTINATION ${AITER_MHA_INSTALL_DIR})
