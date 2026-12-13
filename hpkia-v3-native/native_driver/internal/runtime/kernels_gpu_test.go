// Copyright 2026 HPKIA Authors
// SPDX-License-Identifier: Apache-2.0

package runtime

import (
	"encoding/binary"
	"math"
	"testing"
	"unsafe"

	"hpkia-v3-driver/native_driver/internal/cuda"
)

func bf16FromF32(f float32) uint16 {
	u := math.Float32bits(f)
	lsb := (u >> 16) & 1
	return uint16((u + 0x7FFF + lsb) >> 16)
}

func f32FromBF16(b uint16) float32 {
	return math.Float32frombits(uint32(b) << 16)
}

func fp8ToF32Ref(v uint8) float32 {
	sign := uint32(v>>7) << 31
	exp := uint32((v >> 3) & 0xF)
	man := uint32(v & 0x7)
	if exp == 0 {
		if man == 0 {
			return math.Float32frombits(sign)
		}
		val := float32(man) / 512.0
		if sign != 0 {
			return -val
		}
		return val
	}
	if exp == 15 && man == 7 {
		return float32(math.NaN())
	}
	return math.Float32frombits(sign | ((exp + 120) << 23) | (man << 20))
}

func fwht128Ref(in []float64) []float64 {
	out := append([]float64(nil), in...)
	for h := 1; h < 128; h <<= 1 {
		for i := 0; i < 128; i += h * 2 {
			for j := i; j < i+h; j++ {
				a, b := out[j], out[j+h]
				out[j] = a + b
				out[j+h] = a - b
			}
		}
	}
	sc := 1.0 / math.Sqrt(128.0)
	for i := range out {
		out[i] *= sc
	}
	return out
}

func openGPUForParity(t *testing.T) (*cuda.NativeDriver, *DenseEngine) {
	t.Helper()
	v3Root := v3RepoRoot(t)
	nvrtcDir := findNVRTCLibDir()
	drv, err := cuda.Open(nvrtcDir)
	if err != nil {
		t.Skipf("CUDA driver unavailable: %v", err)
	}
	eng, err := NewDenseEngine(drv, v3Root)
	if err != nil {
		drv.Close()
		if nvrtcDir == "" {
			t.Skipf("NVRTC library unavailable on host PATH/CUDA_PATH: %v", err)
		}
		t.Fatalf("NewDenseEngine: %v", err)
	}
	return drv, eng
}

func TestGPUKernelParityFP8AndRVQNonMultipleOf4(t *testing.T) {
	drv, eng := openGPUForParity(t)
	defer drv.Close()
	defer eng.Close()

	// 1. FP8 GEMV with N=19 (N % 4 == 3!), K=256 -> validates PTX cvt.rn.f16x2.e4m3x2 & N%4 edge guard!
	// Note: keep all GPU calls on the same locked OS thread (avoid t.Run spawning new goroutines).
	{
		const N, K = 19, 256
		wFP8 := make([]byte, N*K)
		sF32 := make([]float32, N)
		sBytes := make([]byte, N*4)
		xF32 := make([]float32, K)
		xBytes := make([]byte, K*2)

		for k := 0; k < K; k++ {
			v := float32((k%11)-5) * 0.125
			b := bf16FromF32(v)
			xF32[k] = f32FromBF16(b)
			binary.LittleEndian.PutUint16(xBytes[k*2:], b)
		}
		for r := 0; r < N; r++ {
			sF32[r] = 0.05 + float32(r)*0.01
			binary.LittleEndian.PutUint32(sBytes[r*4:], math.Float32bits(sF32[r]))
			for k := 0; k < K; k++ {
				// Avoid NaN encodings (0x7F, 0xFF)
				code := uint8((r*37 + k*13) % 126)
				if (r+k)%2 == 1 {
					code |= 0x80
				}
				wFP8[r*K+k] = code
			}
		}

		dW, err := eng.uploadBytes(wFP8)
		if err != nil {
			t.Fatalf("upload dW: %v", err)
		}
		dS, err := eng.uploadBytes(sBytes)
		if err != nil {
			t.Fatalf("upload dS: %v", err)
		}
		dX, err := eng.uploadBytes(xBytes)
		if err != nil {
			t.Fatalf("upload dX: %v", err)
		}
		dOut, err := eng.gpuAlloc(N * 4)
		if err != nil {
			t.Fatalf("alloc dOut: %v", err)
		}

		lw := &linWeight{Kind: "fp8", Rows: N, Cols: K, ScaleIsScalar: 0, WFP8: dW, SFP8: dS}
		if err := eng.runLinOnStream(eng.decodeStream, lw, dX, dX, dOut); err != nil {
			t.Fatalf("fp8_gemv launch: %v", err)
		}
		outBytes := make([]byte, N*4)
		if err := drv.MemcpyDtoHAsync(outBytes, dOut, eng.decodeStream); err != nil {
			t.Fatalf("fp8 DtoH: %v", err)
		}
		if err := drv.StreamSync(eng.decodeStream); err != nil {
			t.Fatalf("fp8 StreamSync: %v", err)
		}

		for r := 0; r < N; r++ {
			var want float64
			for k := 0; k < K; k++ {
				want += float64(fp8ToF32Ref(wFP8[r*K+k])) * float64(xF32[k])
			}
			want *= float64(sF32[r])
			got := float64(math.Float32frombits(binary.LittleEndian.Uint32(outBytes[r*4:])))
			if math.Abs(got-want) > 1e-2 {
				t.Fatalf("fp8_gemv row %d: got=%v want=%v diff=%v", r, got, want, math.Abs(got-want))
			}
		}
		eng.Unload()
	}

	// 2. RVQ G=4 (stages=3) with N=17 (N % 4 == 1!), K=256
	{
		const N, K = 17, 256
		const numV4, numRblk = K / 4, K / 128

		var cb [3][256][4]float32
		var cbBytes [3][]byte
		for s := 0; s < 3; s++ {
			cbBytes[s] = make([]byte, 256*8)
			for e := 0; e < 256; e++ {
				for j := 0; j < 4; j++ {
					b := bf16FromF32(float32(((e+j+s*7)%17)-8) * 0.0625)
					cb[s][e][j] = f32FromBF16(b)
					binary.LittleEndian.PutUint16(cbBytes[s][e*8+j*2:], b)
				}
			}
		}
		var idx [3][]byte
		for s := 0; s < 3; s++ {
			idx[s] = make([]byte, N*numV4)
			for i := range idx[s] {
				idx[s][i] = uint8((i*29 + s*53) & 0xFF)
			}
		}
		rblk := make([]float32, N*numRblk)
		rblkB := make([]byte, N*numRblk*2)
		for i := range rblk {
			b := bf16FromF32(0.5 + float32(i%7)*0.1)
			rblk[i] = f32FromBF16(b)
			binary.LittleEndian.PutUint16(rblkB[i*2:], b)
		}
		xr := make([]float32, K)
		xrB := make([]byte, K*2)
		sk := make([]float32, K)
		skB := make([]byte, K*2)
		for k := 0; k < K; k++ {
			bx := bf16FromF32(float32((k%9)-4) * 0.25)
			bs := bf16FromF32(0.75 + float32(k%5)*0.1)
			xr[k], sk[k] = f32FromBF16(bx), f32FromBF16(bs)
			binary.LittleEndian.PutUint16(xrB[k*2:], bx)
			binary.LittleEndian.PutUint16(skB[k*2:], bs)
		}

		lw := &linWeight{Kind: "rvq_g4_l3", Rows: N, Cols: K, Stages: 3}
		for s := 0; s < 3; s++ {
			lw.Idx[s], _ = eng.uploadBytes(idx[s])
			lw.TL[s], _ = eng.uploadBytes(cbBytes[s])
		}
		lw.Rblk, _ = eng.uploadBytes(rblkB)
		lw.Sk, _ = eng.uploadBytes(skB)
		dXR, _ := eng.uploadBytes(xrB)
		dOut, _ := eng.gpuAlloc(N * 4)

		if err := eng.runLinOnStream(eng.decodeStream, lw, dXR, dXR, dOut); err != nil {
			t.Fatalf("rvq_g4 launch: %v", err)
		}
		outB := make([]byte, N*4)
		if err := drv.MemcpyDtoHAsync(outB, dOut, eng.decodeStream); err != nil {
			t.Fatalf("rvq_g4 DtoH: %v", err)
		}
		if err := drv.StreamSync(eng.decodeStream); err != nil {
			t.Fatalf("rvq_g4 StreamSync: %v", err)
		}

		for r := 0; r < N; r++ {
			var want float64
			for v := 0; v < numV4; v++ {
				rb := float64(rblk[r*numRblk+(v>>5)])
				var sub float64
				for j := 0; j < 4; j++ {
					w := float64(cb[0][idx[0][r*numV4+v]][j]) + float64(cb[1][idx[1][r*numV4+v]][j]) + float64(cb[2][idx[2][r*numV4+v]][j])
					k := v*4 + j
					sub += w * float64(xr[k]) * float64(sk[k])
				}
				want += sub * rb
			}
			got := float64(math.Float32frombits(binary.LittleEndian.Uint32(outB[r*4:])))
			if math.Abs(got-want) > 2e-2 {
				t.Fatalf("rvq_g4 row %d: got=%v want=%v", r, got, want)
			}
		}
		eng.Unload()
	}

	// 3. Fused AddRes+RMSNorm+FWHT128 & Fused SiLU*Mul+FWHT128 parity vs CPU FP64
	{
		const dim = 256
		const eps = float32(1e-6)
		xIn := make([]float32, dim)
		xInB := make([]byte, dim*2)
		delta := make([]float32, dim)
		deltaB := make([]byte, dim*4)
		wNorm := make([]float32, dim)
		wNormB := make([]byte, dim*4)

		for i := 0; i < dim; i++ {
			bx := bf16FromF32(float32((i%13)-6) * 0.25)
			xIn[i] = f32FromBF16(bx)
			binary.LittleEndian.PutUint16(xInB[i*2:], bx)
			delta[i] = float32((i%7)-3) * 0.1
			binary.LittleEndian.PutUint32(deltaB[i*4:], math.Float32bits(delta[i]))
			wNorm[i] = 0.8 + float32(i%5)*0.1
			binary.LittleEndian.PutUint32(wNormB[i*4:], math.Float32bits(wNorm[i]))
		}

		dX, _ := eng.uploadBytes(xInB)
		dD, _ := eng.uploadBytes(deltaB)
		dW, _ := eng.uploadBytes(wNormB)
		dOut, _ := eng.gpuAlloc(dim * 2)
		dim32 := int32(dim)
		eps32 := eps

		if err := drv.LaunchOnStream(eng.kernels.fnFusedAddRMSFWHT, eng.decodeStream, 1, 1, 1, 512, 1, 1, 0, []unsafe.Pointer{
			unsafe.Pointer(&dX), unsafe.Pointer(&dD), unsafe.Pointer(&dW), unsafe.Pointer(&dOut),
			unsafe.Pointer(&dim32), unsafe.Pointer(&eps32),
		}); err != nil {
			t.Fatalf("fused_add_rms_fwht launch: %v", err)
		}
		outB := make([]byte, dim*2)
		if err := drv.MemcpyDtoHAsync(outB, dOut, eng.decodeStream); err != nil {
			t.Fatalf("fused_add_rms_fwht DtoH: %v", err)
		}
		if err := drv.StreamSync(eng.decodeStream); err != nil {
			t.Fatalf("fused_add_rms_fwht StreamSync: %v", err)
		}

		sumSq := 0.0
		added := make([]float64, dim)
		for i := 0; i < dim; i++ {
			v := f32FromBF16(bf16FromF32(xIn[i] + f32FromBF16(bf16FromF32(delta[i]))))
			added[i] = float64(v)
			sumSq += added[i] * added[i]
		}
		invRMS := 1.0 / math.Sqrt(sumSq/float64(dim)+float64(eps))
		normed := make([]float64, dim)
		for i := 0; i < dim; i++ {
			normed[i] = added[i] * invRMS * float64(wNorm[i])
		}
		ref := append(fwht128Ref(normed[:128]), fwht128Ref(normed[128:])...)
		for i := 0; i < dim; i++ {
			got := float64(f32FromBF16(binary.LittleEndian.Uint16(outB[i*2:])))
			if math.Abs(got-ref[i]) > 3e-2 {
				t.Fatalf("fused_add_rms_fwht[%d]: got=%v want=%v", i, got, ref[i])
			}
		}

		// Fused SiLU*Mul+FWHT128
		dGate, _ := eng.uploadBytes(deltaB)
		dUp, _ := eng.uploadBytes(wNormB)
		dSiLUOut, _ := eng.gpuAlloc(dim * 2)
		if err := drv.LaunchOnStream(eng.kernels.fnFusedSiLUMulFWHT, eng.decodeStream, 1, 1, 1, 256, 1, 1, 0, []unsafe.Pointer{
			unsafe.Pointer(&dGate), unsafe.Pointer(&dUp), unsafe.Pointer(&dSiLUOut), unsafe.Pointer(&dim32),
		}); err != nil {
			t.Fatalf("fused_silu_mul_fwht launch: %v", err)
		}
		siluB := make([]byte, dim*2)
		if err := drv.MemcpyDtoHAsync(siluB, dSiLUOut, eng.decodeStream); err != nil {
			t.Fatalf("fused_silu_mul_fwht DtoH: %v", err)
		}
		if err := drv.StreamSync(eng.decodeStream); err != nil {
			t.Fatalf("fused_silu_mul_fwht StreamSync: %v", err)
		}

		mid := make([]float64, dim)
		for i := 0; i < dim; i++ {
			g := float64(delta[i])
			m := float32((g / (1.0 + math.Exp(-g))) * float64(wNorm[i]))
			mid[i] = float64(f32FromBF16(bf16FromF32(m)))
		}
		refS := append(fwht128Ref(mid[:128]), fwht128Ref(mid[128:])...)
		for i := 0; i < dim; i++ {
			got := float64(f32FromBF16(binary.LittleEndian.Uint16(siluB[i*2:])))
			if math.Abs(got-refS[i]) > 2e-2 {
				t.Fatalf("fused_silu_mul_fwht[%d]: got=%v want=%v", i, got, refS[i])
			}
		}
		eng.Unload()
	}
}

func cosineSimF32(a, b []float32) float64 {
	var dot, na, nb float64
	for i := range a {
		fa, fb := float64(a[i]), float64(b[i])
		dot += fa * fb
		na += fa * fa
		nb += fb * fb
	}
	if na == 0 || nb == 0 {
		return 0
	}
	return dot / (math.Sqrt(na) * math.Sqrt(nb))
}

// TestGPUKernelKVQ8OutlierParity validates Q8_0 (INT8 + per-head/per-token FP32 scale)
// against BF16 for both M=1 decode and batched causal prefill under Qwen2.5-style K/V outliers
// (> 448.0, which saturate unscaled FP8 E4M3FN), across head_dim=128 and head_dim=64,
// plus all-zero head edge cases (must remain finite without NaN/Inf).
func TestGPUKernelKVQ8OutlierParity(t *testing.T) {
	drv, eng := openGPUForParity(t)
	defer drv.Close()
	defer eng.Close()

	for _, headDim := range []int{128, 64} {
		const (
			nHeads = 4
			nKV    = 2
			maxSeq = 16
			seqLen = 8
		)
		qDim := nHeads * headDim
		kvDim := nKV * headDim
		halfHD := headDim / 2
		smScale := float32(1.0 / math.Sqrt(float64(headDim)))

		// Precompute RoPE cos/sin LUT
		cosB := make([]byte, maxSeq*halfHD*4)
		sinB := make([]byte, maxSeq*halfHD*4)
		for pos := 0; pos < maxSeq; pos++ {
			for k := 0; k < halfHD; k++ {
				ang := float64(pos) / math.Pow(10000.0, float64(2*k)/float64(headDim))
				binary.LittleEndian.PutUint32(cosB[(pos*halfHD+k)*4:], math.Float32bits(float32(math.Cos(ang))))
				binary.LittleEndian.PutUint32(sinB[(pos*halfHD+k)*4:], math.Float32bits(float32(math.Sin(ang))))
			}
		}
		dCos, _ := eng.uploadBytes(cosB)
		dSin, _ := eng.uploadBytes(sinB)

		// Build synthetic Q, K, V with strong Qwen2.5-like K/V outliers (> 448.0)
		// and an all-zero head at tok == seqLen-1, kv_h == 1 to test zero-scale safety.
		qF32 := make([]float32, seqLen*qDim)
		kF32 := make([]float32, seqLen*kvDim)
		vF32 := make([]float32, seqLen*kvDim)
		for s := 0; s < seqLen; s++ {
			for i := 0; i < qDim; i++ {
				qF32[s*qDim+i] = float32(((s*17+i*7)%19)-9) * 0.015
			}
			for h := 0; h < nKV; h++ {
				for d := 0; d < headDim; d++ {
					idx := s*kvDim + h*headDim + d
					if s == seqLen-1 && h == 1 {
						kF32[idx] = 0.0
						vF32[idx] = 0.0
						continue
					}
					baseK := float32(((s*13+h*5+d*3)%23)-11) * 0.25
					baseV := float32(((s*11+h*7+d*5)%17)-8) * 0.30
					// Inject large outliers (> 448.0, up to ~1200) on specific channels
					if d == 3 || d == headDim-5 {
						if (s+h)%2 == 0 {
							baseK = 1150.0
							baseV = -980.0
						} else {
							baseK = -1240.0
							baseV = 1050.0
						}
					}
					kF32[idx] = baseK
					vF32[idx] = baseV
				}
			}
		}

		f32ToBytes := func(vals []float32) []byte {
			b := make([]byte, len(vals)*4)
			for i, v := range vals {
				binary.LittleEndian.PutUint32(b[i*4:], math.Float32bits(v))
			}
			return b
		}
		dQBatch, _ := eng.uploadBytes(f32ToBytes(qF32))
		dKBatch, _ := eng.uploadBytes(f32ToBytes(kF32))
		dVBatch, _ := eng.uploadBytes(f32ToBytes(vF32))

		runPrefillAndDecode := func(kvMode int32) (prefillOut []float32, decodeOut []float32) {
			bytesPerElem := uint64(2)
			if kvMode != kvModeBF16 {
				bytesPerElem = 1
			}
			kvBytes := uint64(nKV) * uint64(maxSeq) * uint64(headDim) * bytesPerElem
			dKCache, _ := eng.gpuAlloc(kvBytes)
			dVCache, _ := eng.gpuAlloc(kvBytes)
			var dKScale, dVScale cuda.DevPtr
			if kvMode == kvModeQ8_0 {
				scBytes := uint64(nKV) * uint64(maxSeq) * 4
				dKScale, _ = eng.gpuAlloc(scBytes)
				dVScale, _ = eng.gpuAlloc(scBytes)
			}
			dQBF16, _ := eng.gpuAlloc(uint64(seqLen*qDim) * 2)
			dOutPrefill, _ := eng.gpuAlloc(uint64(seqLen*qDim) * 2)

			var nullPtr cuda.DevPtr
			startPos32 := int32(0)
			maxSeq32 := int32(maxSeq)
			nHeads32 := int32(nHeads)
			nKV32 := int32(nKV)
			hd32 := int32(headDim)
			eps32 := float32(1e-6)
			ropeInter := int32(0)
			qkvBlocks := uint32(nHeads + 2*nKV)

			// 1. Batched prefill write + causal attention
			if err := drv.LaunchOnStream(eng.kernels.fnQKVRoPEKVBatch, eng.decodeStream, qkvBlocks, uint32(seqLen), 1, uint32(headDim), 1, 1, 0, []unsafe.Pointer{
				unsafe.Pointer(&dQBatch), unsafe.Pointer(&dKBatch), unsafe.Pointer(&dVBatch),
				unsafe.Pointer(&nullPtr), unsafe.Pointer(&nullPtr), unsafe.Pointer(&nullPtr),
				unsafe.Pointer(&nullPtr), unsafe.Pointer(&nullPtr),
				unsafe.Pointer(&dQBF16), unsafe.Pointer(&dKCache), unsafe.Pointer(&dVCache),
				unsafe.Pointer(&dKScale), unsafe.Pointer(&dVScale),
				unsafe.Pointer(&startPos32), unsafe.Pointer(&maxSeq32), unsafe.Pointer(&nHeads32),
				unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32), unsafe.Pointer(&eps32),
				unsafe.Pointer(&dCos), unsafe.Pointer(&dSin), unsafe.Pointer(&ropeInter), unsafe.Pointer(&kvMode),
			}); err != nil {
				t.Fatalf("headDim=%d kvMode=%d fnQKVRoPEKVBatch: %v", headDim, kvMode, err)
			}
			if err := drv.LaunchOnStream(eng.kernels.fnCausalGQAPrefill, eng.decodeStream, uint32(nHeads), uint32(seqLen), 1, 256, 1, 1, 0, []unsafe.Pointer{
				unsafe.Pointer(&dQBF16), unsafe.Pointer(&dKCache), unsafe.Pointer(&dVCache),
				unsafe.Pointer(&dKScale), unsafe.Pointer(&dVScale), unsafe.Pointer(&dOutPrefill),
				unsafe.Pointer(&startPos32), unsafe.Pointer(&maxSeq32), unsafe.Pointer(&nHeads32),
				unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32), unsafe.Pointer(&kvMode), unsafe.Pointer(&smScale),
			}); err != nil {
				t.Fatalf("headDim=%d kvMode=%d fnCausalGQAPrefill: %v", headDim, kvMode, err)
			}

			prefillB := make([]byte, seqLen*qDim*2)
			if err := drv.MemcpyDtoHAsync(prefillB, dOutPrefill, eng.decodeStream); err != nil {
				t.Fatalf("prefill DtoH: %v", err)
			}

			// 2. M=1 decode write at pos = seqLen-1 + fast GQA decode
			lastPos := int32(seqLen - 1)
			posBytes := make([]byte, 4)
			binary.LittleEndian.PutUint32(posBytes, uint32(lastPos))
			dPos, _ := eng.uploadBytes(posBytes)
			dQ1, _ := eng.uploadBytes(f32ToBytes(qF32[(seqLen-1)*qDim : seqLen*qDim]))
			dK1, _ := eng.uploadBytes(f32ToBytes(kF32[(seqLen-1)*kvDim : seqLen*kvDim]))
			dV1, _ := eng.uploadBytes(f32ToBytes(vF32[(seqLen-1)*kvDim : seqLen*kvDim]))
			dQ1BF16, _ := eng.gpuAlloc(uint64(qDim) * 2)
			dOutDec, _ := eng.gpuAlloc(uint64(qDim) * 2)

			if err := drv.LaunchOnStream(eng.kernels.fnQKVRoPEKV, eng.decodeStream, qkvBlocks, 1, 1, uint32(headDim), 1, 1, 0, []unsafe.Pointer{
				unsafe.Pointer(&dQ1), unsafe.Pointer(&dK1), unsafe.Pointer(&dV1),
				unsafe.Pointer(&nullPtr), unsafe.Pointer(&nullPtr), unsafe.Pointer(&nullPtr),
				unsafe.Pointer(&nullPtr), unsafe.Pointer(&nullPtr),
				unsafe.Pointer(&dQ1BF16), unsafe.Pointer(&dKCache), unsafe.Pointer(&dVCache),
				unsafe.Pointer(&dKScale), unsafe.Pointer(&dVScale),
				unsafe.Pointer(&dPos), unsafe.Pointer(&maxSeq32), unsafe.Pointer(&nHeads32),
				unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32), unsafe.Pointer(&eps32),
				unsafe.Pointer(&dCos), unsafe.Pointer(&dSin), unsafe.Pointer(&ropeInter), unsafe.Pointer(&kvMode),
			}); err != nil {
				t.Fatalf("headDim=%d kvMode=%d fnQKVRoPEKV: %v", headDim, kvMode, err)
			}
			if err := drv.LaunchOnStream(eng.kernels.fnGQADecode, eng.decodeStream, uint32(nHeads), 1, 1, 256, 1, 1, 0, []unsafe.Pointer{
				unsafe.Pointer(&dQ1BF16), unsafe.Pointer(&dKCache), unsafe.Pointer(&dVCache),
				unsafe.Pointer(&dKScale), unsafe.Pointer(&dVScale), unsafe.Pointer(&dOutDec),
				unsafe.Pointer(&dPos), unsafe.Pointer(&maxSeq32), unsafe.Pointer(&nHeads32),
				unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32), unsafe.Pointer(&kvMode), unsafe.Pointer(&smScale),
			}); err != nil {
				t.Fatalf("headDim=%d kvMode=%d fnGQADecode: %v", headDim, kvMode, err)
			}
			decB := make([]byte, qDim*2)
			if err := drv.MemcpyDtoHAsync(decB, dOutDec, eng.decodeStream); err != nil {
				t.Fatalf("decode DtoH: %v", err)
			}
			if err := drv.StreamSync(eng.decodeStream); err != nil {
				t.Fatalf("StreamSync: %v", err)
			}

			prefillOut = make([]float32, seqLen*qDim)
			for i := range prefillOut {
				prefillOut[i] = f32FromBF16(binary.LittleEndian.Uint16(prefillB[i*2:]))
			}
			decodeOut = make([]float32, qDim)
			for i := range decodeOut {
				decodeOut[i] = f32FromBF16(binary.LittleEndian.Uint16(decB[i*2:]))
			}
			return prefillOut, decodeOut
		}

		bf16Pre, bf16Dec := runPrefillAndDecode(kvModeBF16)
		q8Pre, q8Dec := runPrefillAndDecode(kvModeQ8_0)
		fp8Pre, _ := runPrefillAndDecode(kvModeFP8)

		for i, v := range q8Pre {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				t.Fatalf("headDim=%d q8_0 prefill produced non-finite value at %d: %v", headDim, i, v)
			}
		}
		for i, v := range q8Dec {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				t.Fatalf("headDim=%d q8_0 decode produced non-finite value at %d: %v", headDim, i, v)
			}
		}

		cosPreQ8 := cosineSimF32(bf16Pre, q8Pre)
		cosDecQ8 := cosineSimF32(bf16Dec, q8Dec)
		cosPreFP8 := cosineSimF32(bf16Pre, fp8Pre)
		t.Logf("head_dim=%d | Q8_0 vs BF16: prefill_cos=%.6f decode_cos=%.6f | unscaled FP8 prefill_cos=%.6f",
			headDim, cosPreQ8, cosDecQ8, cosPreFP8)

		if cosPreQ8 < 0.998 {
			t.Fatalf("headDim=%d Q8_0 prefill cosine too low: got %.6f, want >= 0.998", headDim, cosPreQ8)
		}
		if cosDecQ8 < 0.998 {
			t.Fatalf("headDim=%d Q8_0 decode cosine too low: got %.6f, want >= 0.998", headDim, cosDecQ8)
		}
		if cosPreQ8 <= cosPreFP8 {
			t.Fatalf("headDim=%d expected Q8_0 (%.6f) to beat unscaled FP8 (%.6f) under >448 outliers", headDim, cosPreQ8, cosPreFP8)
		}
		eng.Unload()
	}
}
