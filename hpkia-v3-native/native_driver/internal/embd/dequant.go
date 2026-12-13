// Copyright 2026 HPKIA Authors
// SPDX-License-Identifier: Apache-2.0

package embd

import (
	"encoding/binary"
	"fmt"
	"math"
)

// Table holds the raw quantized `token_embd.weight` bytes in CPU RAM and
// dequantizes individual token rows to BF16 on demand (< 5 us per token).
type Table struct {
	Kind string
	Rows int
	Cols int
	Raw  []byte
}

func fp16ToF32(h uint16) float32 {
	sign := uint32(h>>15) << 31
	exp := uint32((h >> 10) & 0x1F)
	man := uint32(h & 0x3FF)
	if exp == 0 {
		if man == 0 {
			return math.Float32frombits(sign)
		}
		v := float32(man) * (1.0 / float32(1<<24))
		if sign != 0 {
			return -v
		}
		return v
	}
	if exp == 31 {
		return math.Float32frombits(sign | 0x7F800000 | (man << 13))
	}
	return math.Float32frombits(sign | ((exp + 112) << 23) | (man << 13))
}

func f32ToBF16(f float32) uint16 {
	u := math.Float32bits(f)
	lsb := (u >> 16) & 1
	return uint16((u + 0x7FFF + lsb) >> 16)
}

func f32ToFP8E4M3(f float32) uint8 {
	if f > 448.0 {
		f = 448.0
	} else if f < -448.0 {
		f = -448.0
	}
	u := math.Float32bits(f)
	sign := uint8((u >> 24) & 0x80)
	af := float32(math.Abs(float64(f)))
	if af < 1.0/1024.0 {
		return sign
	}
	if af < 1.0/64.0 {
		m := int(math.Round(float64(af * 512.0)))
		if m <= 0 {
			return sign
		}
		if m >= 8 {
			return sign | (1 << 3)
		}
		return sign | uint8(m)
	}
	exp32 := (u >> 23) & 0xFF
	man32 := u & 0x7FFFFF
	exp8 := int(exp32) - 127 + 7
	manR := man32 >> 20
	rem := man32 & ((1 << 20) - 1)
	if rem > (1<<19) || (rem == (1<<19) && (manR&1) != 0) {
		manR++
		if manR >= 8 {
			manR = 0
			exp8++
		}
	}
	if exp8 <= 0 {
		return sign
	}
	if exp8 >= 15 && (exp8 > 15 || manR > 6) {
		exp8 = 15
		manR = 6
	}
	return sign | (uint8(exp8) << 3) | uint8(manR)
}

// RowF32 dequantizes a single token embedding row [Cols] into float32.
func (t *Table) RowF32(tok int, dst []float32) error {
	if t.Rows <= 0 || t.Cols <= 0 {
		return fmt.Errorf("invalid embedding shape %dx%d", t.Rows, t.Cols)
	}
	if len(dst) < t.Cols {
		return fmt.Errorf("destination buffer too small: got %d, need %d", len(dst), t.Cols)
	}
	if tok < 0 || tok >= t.Rows {
		tok = 0
	}
	needBytes := func(rowBytes int) error {
		if (tok+1)*rowBytes > len(t.Raw) {
			return fmt.Errorf("truncated embedding buffer for %s: need %d bytes, have %d", t.Kind, (tok+1)*rowBytes, len(t.Raw))
		}
		return nil
	}
	switch t.Kind {
	case "bf16":
		if err := needBytes(t.Cols * 2); err != nil {
			return err
		}
		off := tok * t.Cols * 2
		for i := 0; i < t.Cols; i++ {
			u := binary.LittleEndian.Uint16(t.Raw[off+i*2:])
			dst[i] = math.Float32frombits(uint32(u) << 16)
		}
	case "f32", "gguf_0":
		if err := needBytes(t.Cols * 4); err != nil {
			return err
		}
		off := tok * t.Cols * 4
		for i := 0; i < t.Cols; i++ {
			dst[i] = math.Float32frombits(binary.LittleEndian.Uint32(t.Raw[off+i*4:]))
		}
	case "gguf_1":
		if err := needBytes(t.Cols * 2); err != nil {
			return err
		}
		off := tok * t.Cols * 2
		for i := 0; i < t.Cols; i++ {
			dst[i] = fp16ToF32(binary.LittleEndian.Uint16(t.Raw[off+i*2:]))
		}
	case "gguf_8": // Q8_0: 32 elems / 34 bytes
		nBlk := t.Cols / 32
		if err := needBytes(nBlk * 34); err != nil {
			return err
		}
		rowOff := tok * nBlk * 34
		for b := 0; b < nBlk; b++ {
			bo := rowOff + b*34
			d := fp16ToF32(binary.LittleEndian.Uint16(t.Raw[bo:]))
			base := b * 32
			for i := 0; i < 32; i++ {
				dst[base+i] = d * float32(int8(t.Raw[bo+2+i]))
			}
		}
	case "gguf_6": // Q5_0: 32 elems / 22 bytes
		nBlk := t.Cols / 32
		if err := needBytes(nBlk * 22); err != nil {
			return err
		}
		rowOff := tok * nBlk * 22
		for b := 0; b < nBlk; b++ {
			bo := rowOff + b*22
			d := fp16ToF32(binary.LittleEndian.Uint16(t.Raw[bo:]))
			qh := binary.LittleEndian.Uint32(t.Raw[bo+2:])
			base := b * 32
			for j := 0; j < 16; j++ {
				q := t.Raw[bo+6+j]
				xh0 := ((qh >> uint(j)) & 1) << 4
				xh1 := ((qh >> uint(j+16)) & 1) << 4
				x0 := int((uint32(q&0x0F) | xh0)) - 16
				x1 := int((uint32(q>>4) | xh1)) - 16
				dst[base+j] = float32(x0) * d
				dst[base+16+j] = float32(x1) * d
			}
		}
	case "gguf_12": // Q4_K: 256 elems / 144 bytes
		nBlk := t.Cols / 256
		if err := needBytes(nBlk * 144); err != nil {
			return err
		}
		rowOff := tok * nBlk * 144
		for b := 0; b < nBlk; b++ {
			bo := rowOff + b*144
			d := fp16ToF32(binary.LittleEndian.Uint16(t.Raw[bo:]))
			dmin := fp16ToF32(binary.LittleEndian.Uint16(t.Raw[bo+2:]))
			sc := t.Raw[bo+4 : bo+16]
			qs := t.Raw[bo+16 : bo+144]
			var scales, mins [8]float32
			for j := 0; j < 4; j++ {
				scales[j] = float32(sc[j] & 63)
				mins[j] = float32(sc[j+4] & 63)
			}
			for j := 4; j < 8; j++ {
				scales[j] = float32((sc[j+4] & 0xF) | ((sc[j-4] >> 6) << 4))
				mins[j] = float32((sc[j+4] >> 4) | ((sc[j] >> 6) << 4))
			}
			base := b * 256
			for g := 0; g < 4; g++ {
				d0, m0 := d*scales[2*g], dmin*mins[2*g]
				d1, m1 := d*scales[2*g+1], dmin*mins[2*g+1]
				qChunk := qs[g*32 : (g+1)*32]
				for i := 0; i < 32; i++ {
					q := qChunk[i]
					dst[base+g*64+i] = d0*float32(q&0x0F) - m0
					dst[base+g*64+32+i] = d1*float32(q>>4) - m1
				}
			}
		}
	case "gguf_14": // Q6_K: 256 elems / 210 bytes
		nBlk := t.Cols / 256
		if err := needBytes(nBlk * 210); err != nil {
			return err
		}
		rowOff := tok * nBlk * 210
		for b := 0; b < nBlk; b++ {
			bo := rowOff + b*210
			ql := t.Raw[bo : bo+128]
			qh := t.Raw[bo+128 : bo+192]
			sc := t.Raw[bo+192 : bo+208]
			d := fp16ToF32(binary.LittleEndian.Uint16(t.Raw[bo+208:]))
			base := b * 256
			for half := 0; half < 2; half++ {
				qlH := ql[half*64 : (half+1)*64]
				qhH := qh[half*32 : (half+1)*32]
				scH := sc[half*8 : (half+1)*8]
				hBase := base + half*128
				for l := 0; l < 32; l++ {
					is := l / 16
					q1 := int((qlH[l]&0xF)|(((qhH[l]>>0)&3)<<4)) - 32
					q2 := int((qlH[l+32]&0xF)|(((qhH[l]>>2)&3)<<4)) - 32
					q3 := int((qlH[l]>>4)|(((qhH[l]>>4)&3)<<4)) - 32
					q4 := int((qlH[l+32]>>4)|(((qhH[l]>>6)&3)<<4)) - 32
					dst[hBase+l] = d * float32(int8(scH[is+0])) * float32(q1)
					dst[hBase+32+l] = d * float32(int8(scH[is+2])) * float32(q2)
					dst[hBase+64+l] = d * float32(int8(scH[is+4])) * float32(q3)
					dst[hBase+96+l] = d * float32(int8(scH[is+6])) * float32(q4)
				}
			}
		}
	default:
		return fmt.Errorf("unsupported embedding kind %q", t.Kind)
	}
	return nil
}

// RowBF16Bytes dequantizes a single token embedding row directly into little-endian BF16 bytes.
func (t *Table) RowBF16Bytes(tok int, scratchF32 []float32, dstBF16 []byte) error {
	if err := t.RowF32(tok, scratchF32); err != nil {
		return err
	}
	for i := 0; i < t.Cols; i++ {
		binary.LittleEndian.PutUint16(dstBF16[i*2:], f32ToBF16(scratchF32[i]))
	}
	return nil
}

// QuantizeToFP8 builds tied `lm_head` FP8 weights [Rows, Cols] + per-row f32 scales when `output.weight` is omitted.
func (t *Table) QuantizeToFP8() ([]byte, []byte, error) {
	wFP8 := make([]byte, t.Rows*t.Cols)
	scales := make([]byte, t.Rows*4)
	row := make([]float32, t.Cols)
	for r := 0; r < t.Rows; r++ {
		if err := t.RowF32(r, row); err != nil {
			return nil, nil, err
		}
		var maxAbs float32
		for _, v := range row {
			av := float32(math.Abs(float64(v)))
			if av > maxAbs {
				maxAbs = av
			}
		}
		sc := maxAbs / 448.0
		if sc < 1e-8 {
			sc = 1e-8
		}
		invSc := 1.0 / sc
		binary.LittleEndian.PutUint32(scales[r*4:], math.Float32bits(sc))
		off := r * t.Cols
		for c := 0; c < t.Cols; c++ {
			wFP8[off+c] = f32ToFP8E4M3(row[c] * invSc)
		}
	}
	return wFP8, scales, nil
}
