// Copyright 2026 HPKIA Authors
// SPDX-License-Identifier: Apache-2.0

package migrations

import _ "embed"

//go:embed 001_initial_schema.up.sql
var InitialSchemaSQL string
