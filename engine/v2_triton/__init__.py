# Copyright 2026 HPKIA Authors
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Original repository: https://github.com/thiag02011/HPKIA

"""HPKIA v2.0 Open Reference Engine (Python / Triton, Apache 2.0)."""

from .bench_json import BenchmarkRunner
from .chat_cli import ChatSession, load_runtime, run_chat_cli
from .contracts import (
    BaseCartridgeRuntime,
    BenchmarkReportJSON,
    BenchmarkSuite,
    HPKIAHeader,
    HPKIAMeta,
    OptimizerStage,
    TensorIndexEntry,
)
from .converter import (
    ConverterStage,
    convert_dense_to_hpkia,
    convert_moe_to_hpkia_binary,
    convert_to_hpkia,
    repack_legacy_moe_pickle_to_binary,
    resolve_model_source,
)
from .dense_runtime import DenseRuntime, HPKIAV2Runtime
from .distiller import DistillerStage, distill_hpkia, run_v11_gptq_pack, select_auto_train_from
from .format import GGUFBPE, HPKIAReader, HPKIAWriter, read_hpkia_header
from .moe_runtime import MoERuntime, QwenMoERuntime

__all__ = [
    "BaseCartridgeRuntime",
    "BenchmarkReportJSON",
    "BenchmarkRunner",
    "BenchmarkSuite",
    "ChatSession",
    "ConverterStage",
    "DenseRuntime",
    "DistillerStage",
    "GGUFBPE",
    "HPKIAHeader",
    "HPKIAMeta",
    "HPKIAReader",
    "HPKIAV2Runtime",
    "HPKIAWriter",
    "MoERuntime",
    "OptimizerStage",
    "QwenMoERuntime",
    "TensorIndexEntry",
    "convert_dense_to_hpkia",
    "convert_moe_to_hpkia_binary",
    "convert_to_hpkia",
    "distill_hpkia",
    "load_runtime",
    "read_hpkia_header",
    "repack_legacy_moe_pickle_to_binary",
    "resolve_model_source",
    "run_chat_cli",
    "run_v11_gptq_pack",
    "select_auto_train_from",
]
