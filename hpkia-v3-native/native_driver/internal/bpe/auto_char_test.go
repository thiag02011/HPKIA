package bpe

import (
	"reflect"
	"testing"
)

// --- Encode (5 subtestes, att=2) ---
func TestEncode_Auto(t *testing.T) {
	t.Run("CasoValido_0", func(sub *testing.T) {
		inst := New([]string{"a", "b"}, []string{"aa", "ab"})
		got := inst.Encode("abc")
		want := []int32{0, 1}
		if !reflect.DeepEqual(got, want) {
			sub.Fatalf("got %#v, want %#v", got, want)
		}
	})
	t.Run("CasoBorda1_1", func(sub *testing.T) {
		inst := New([]string{"a", "b"}, []string{"aa", "ab"})
		got := inst.Encode("")
		want := []int32(nil)
		if !reflect.DeepEqual(got, want) {
			sub.Fatalf("got %#v, want %#v", got, want)
		}
	})
	t.Run("CasoBorda2_2", func(sub *testing.T) {
		inst := New([]string{"a", "b"}, []string{"aa", "ab"})
		got := inst.Encode("a")
		want := []int32{0}
		if !reflect.DeepEqual(got, want) {
			sub.Fatalf("got %#v, want %#v", got, want)
		}
	})
	t.Run("CasoBorda3_3", func(sub *testing.T) {
		inst := New([]string{"a", "b"}, []string{"aa", "ab"})
		got := inst.Encode("ab")
		want := []int32{0, 1}
		if !reflect.DeepEqual(got, want) {
			sub.Fatalf("got %#v, want %#v", got, want)
		}
	})
	t.Run("CasoBorda4_4", func(sub *testing.T) {
		inst := New([]string{"a", "b"}, []string{"aa", "ab"})
		got := inst.Encode("abc")
		want := []int32{0, 1}
		if !reflect.DeepEqual(got, want) {
			sub.Fatalf("got %#v, want %#v", got, want)
		}
	})
}

// --- Decode (5 subtestes, att=1) ---
func TestDecode_Auto(t *testing.T) {
	t.Run("CasoValido_0", func(sub *testing.T) {
		inst := New([]string{"a", "b"}, []string{"a", "b"})
		got := inst.Decode([]int32{1, 2})
		want := "b"
		if !reflect.DeepEqual(got, want) {
			sub.Fatalf("got %#v, want %#v", got, want)
		}
	})
	t.Run("CasoBorda1_1", func(sub *testing.T) {
		inst := New([]string{"a", "b"}, []string{"a", "b"})
		got := inst.Decode([]int32{0})
		want := "a"
		if !reflect.DeepEqual(got, want) {
			sub.Fatalf("got %#v, want %#v", got, want)
		}
	})
	t.Run("CasoBorda2_2", func(sub *testing.T) {
		inst := New([]string{"a", "b"}, []string{"a", "b"})
		got := inst.Decode([]int32{-1})
		want := ""
		if !reflect.DeepEqual(got, want) {
			sub.Fatalf("got %#v, want %#v", got, want)
		}
	})
	t.Run("CasoBorda3_3", func(sub *testing.T) {
		inst := New([]string{"a", "b"}, []string{"a", "b"})
		got := inst.Decode([]int32{3})
		want := ""
		if !reflect.DeepEqual(got, want) {
			sub.Fatalf("got %#v, want %#v", got, want)
		}
	})
	t.Run("CasoBorda4_4", func(sub *testing.T) {
		inst := New([]string{"a", "b"}, []string{"a", "b"})
		got := inst.Decode([]int32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10})
		want := "b"
		if !reflect.DeepEqual(got, want) {
			sub.Fatalf("got %#v, want %#v", got, want)
		}
	})
}

// --- EOSIDs (5 subtestes, att=2) ---
func TestEOSIDs_Auto(t *testing.T) {
	t.Run("CasoValido_0", func(sub *testing.T) {
		inst := New([]string{"<|eot_id|>", "<|end_of_text|>", "</s>"}, []string{"a", "b", "c"})
		got := inst.EOSIDs(0)
		want := map[int32]bool{0:true, 1:true, 2:true}
		if !reflect.DeepEqual(got, want) {
			sub.Fatalf("got %#v, want %#v", got, want)
		}
	})
	t.Run("CasoBorda1_1", func(sub *testing.T) {
		inst := New([]string{"<|eot_id|>", "<|end_of_text|>", "</s>"}, []string{"a", "b", "c"})
		got := inst.EOSIDs(-1)
		want := map[int32]bool{0:true, 1:true, 2:true}
		if !reflect.DeepEqual(got, want) {
			sub.Fatalf("got %#v, want %#v", got, want)
		}
	})
	t.Run("CasoBorda2_2", func(sub *testing.T) {
		inst := New([]string{"<|eot_id|>", "<|end_of_text|>", "</s>"}, []string{"a", "b", "c"})
		got := inst.EOSIDs(1000000)
		want := map[int32]bool{0:true, 1:true, 2:true, 1000000:true}
		if !reflect.DeepEqual(got, want) {
			sub.Fatalf("got %#v, want %#v", got, want)
		}
	})
	t.Run("CasoBorda3_3", func(sub *testing.T) {
		inst := New([]string{"<|eot_id|>", "<|end_of_text|>", "</s>"}, []string{"a", "b", "c"})
		got := inst.EOSIDs(5)
		want := map[int32]bool{0:true, 1:true, 2:true, 5:true}
		if !reflect.DeepEqual(got, want) {
			sub.Fatalf("got %#v, want %#v", got, want)
		}
	})
	t.Run("CasoBorda4_4", func(sub *testing.T) {
		inst := New([]string{"<|eot_id|>", "<|end_of_text|>", "</s>"}, []string{"a", "b", "c"})
		got := inst.EOSIDs(3)
		want := map[int32]bool{0:true, 1:true, 2:true, 3:true}
		if !reflect.DeepEqual(got, want) {
			sub.Fatalf("got %#v, want %#v", got, want)
		}
	})
}
