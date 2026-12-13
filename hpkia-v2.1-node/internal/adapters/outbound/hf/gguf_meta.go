// Copyright 2026 HPKIA Authors
// SPDX-License-Identifier: Apache-2.0

package hf

import (
	"bufio"
	"encoding/binary"
	"fmt"
	"io"
	"os"
)

type GGUFMeta struct {
	Arch       string
	BlockCount int
	HiddenDim  int
	NHeads     int
	NKV        int
	HeadDim    int
}

const (
	ggufTypeUint8   = 0
	ggufTypeInt8    = 1
	ggufTypeUint16  = 2
	ggufTypeInt16   = 3
	ggufTypeUint32  = 4
	ggufTypeInt32   = 5
	ggufTypeFloat32 = 6
	ggufTypeBool    = 7
	ggufTypeString  = 8
	ggufTypeArray   = 9
	ggufTypeUint64  = 10
	ggufTypeInt64   = 11
	ggufTypeFloat64 = 12
)

// ReadGGUFMeta reads key architectural fields from a GGUF v2/v3 header in pure Go.
func ReadGGUFMeta(path string) (GGUFMeta, error) {
	f, err := os.Open(path)
	if err != nil {
		return GGUFMeta{}, err
	}
	defer f.Close()

	r := bufio.NewReaderSize(f, 64*1024)
	var magic [4]byte
	if _, err := io.ReadFull(r, magic[:]); err != nil {
		return GGUFMeta{}, err
	}
	if string(magic[:]) != "GGUF" {
		return GGUFMeta{}, fmt.Errorf("not a GGUF file: magic=%q", magic[:])
	}

	var version uint32
	if err := binary.Read(r, binary.LittleEndian, &version); err != nil {
		return GGUFMeta{}, err
	}
	var tensorCount, kvCount uint64
	if err := binary.Read(r, binary.LittleEndian, &tensorCount); err != nil {
		return GGUFMeta{}, err
	}
	if err := binary.Read(r, binary.LittleEndian, &kvCount); err != nil {
		return GGUFMeta{}, err
	}

	kvs := make(map[string]any, 64)
	for i := uint64(0); i < kvCount; i++ {
		key, err := readGGUFString(r)
		if err != nil {
			return GGUFMeta{}, err
		}
		var vtype uint32
		if err := binary.Read(r, binary.LittleEndian, &vtype); err != nil {
			return GGUFMeta{}, err
		}
		// Skip large tokenizer arrays without allocating them into memory.
		if vtype == ggufTypeArray {
			if err := skipGGUFArray(r); err != nil {
				return GGUFMeta{}, err
			}
			continue
		}
		val, err := readGGUFScalar(r, vtype)
		if err != nil {
			return GGUFMeta{}, err
		}
		kvs[key] = val
	}

	arch, _ := kvs["general.architecture"].(string)
	if arch == "" {
		arch = "unknown"
	}
	m := GGUFMeta{
		Arch:       arch,
		BlockCount: asInt(kvs[arch+".block_count"]),
		HiddenDim:  asInt(kvs[arch+".embedding_length"]),
		NHeads:     asInt(kvs[arch+".attention.head_count"]),
		NKV:        asInt(kvs[arch+".attention.head_count_kv"]),
		HeadDim:    asInt(kvs[arch+".attention.key_length"]),
	}
	if m.NKV <= 0 {
		m.NKV = m.NHeads
	}
	if m.HeadDim <= 0 && m.NHeads > 0 && m.HiddenDim > 0 {
		m.HeadDim = m.HiddenDim / m.NHeads
	}
	if m.HeadDim <= 0 {
		m.HeadDim = 128
	}
	return m, nil
}

func readGGUFString(r io.Reader) (string, error) {
	var n uint64
	if err := binary.Read(r, binary.LittleEndian, &n); err != nil {
		return "", err
	}
	if n > 16*1024*1024 {
		return "", fmt.Errorf("gguf string too large: %d", n)
	}
	buf := make([]byte, n)
	if _, err := io.ReadFull(r, buf); err != nil {
		return "", err
	}
	return string(buf), nil
}

func readGGUFScalar(r io.Reader, vtype uint32) (any, error) {
	switch vtype {
	case ggufTypeUint8:
		var v uint8
		return v, binary.Read(r, binary.LittleEndian, &v)
	case ggufTypeInt8:
		var v int8
		return v, binary.Read(r, binary.LittleEndian, &v)
	case ggufTypeUint16:
		var v uint16
		return v, binary.Read(r, binary.LittleEndian, &v)
	case ggufTypeInt16:
		var v int16
		return v, binary.Read(r, binary.LittleEndian, &v)
	case ggufTypeUint32:
		var v uint32
		return v, binary.Read(r, binary.LittleEndian, &v)
	case ggufTypeInt32:
		var v int32
		return v, binary.Read(r, binary.LittleEndian, &v)
	case ggufTypeFloat32:
		var v float32
		return v, binary.Read(r, binary.LittleEndian, &v)
	case ggufTypeBool:
		var v uint8
		return v != 0, binary.Read(r, binary.LittleEndian, &v)
	case ggufTypeString:
		return readGGUFString(r)
	case ggufTypeUint64:
		var v uint64
		return v, binary.Read(r, binary.LittleEndian, &v)
	case ggufTypeInt64:
		var v int64
		return v, binary.Read(r, binary.LittleEndian, &v)
	case ggufTypeFloat64:
		var v float64
		return v, binary.Read(r, binary.LittleEndian, &v)
	default:
		return nil, fmt.Errorf("unsupported gguf value type %d", vtype)
	}
}

func skipGGUFArray(r io.Reader) error {
	var elemType uint32
	var count uint64
	if err := binary.Read(r, binary.LittleEndian, &elemType); err != nil {
		return err
	}
	if err := binary.Read(r, binary.LittleEndian, &count); err != nil {
		return err
	}
	fixedSize := ggufScalarBytes(elemType)
	if fixedSize > 0 {
		_, err := io.CopyN(io.Discard, r, int64(count)*int64(fixedSize))
		return err
	}
	for i := uint64(0); i < count; i++ {
		if elemType == ggufTypeString {
			var slen uint64
			if err := binary.Read(r, binary.LittleEndian, &slen); err != nil {
				return err
			}
			if _, err := io.CopyN(io.Discard, r, int64(slen)); err != nil {
				return err
			}
		} else if elemType == ggufTypeArray {
			if err := skipGGUFArray(r); err != nil {
				return err
			}
		} else {
			if _, err := readGGUFScalar(r, elemType); err != nil {
				return err
			}
		}
	}
	return nil
}

func ggufScalarBytes(t uint32) int {
	switch t {
	case ggufTypeUint8, ggufTypeInt8, ggufTypeBool:
		return 1
	case ggufTypeUint16, ggufTypeInt16:
		return 2
	case ggufTypeUint32, ggufTypeInt32, ggufTypeFloat32:
		return 4
	case ggufTypeUint64, ggufTypeInt64, ggufTypeFloat64:
		return 8
	default:
		return 0
	}
}

func asInt(v any) int {
	switch x := v.(type) {
	case uint8:
		return int(x)
	case int8:
		return int(x)
	case uint16:
		return int(x)
	case int16:
		return int(x)
	case uint32:
		return int(x)
	case int32:
		return int(x)
	case uint64:
		return int(x)
	case int64:
		return int(x)
	default:
		return 0
	}
}
