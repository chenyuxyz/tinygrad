"""Apple compiler output for M4 Max (g16s). MOV, MOVI, SST, float width casts and WAIT use the g15s samples in agx-disassembler's isa_probes.json."""
import struct, sys
from unittest.mock import patch
from tinygrad import dtypes
from tinygrad.codegen import to_program
from tinygrad.helpers import Target
from tinygrad.renderer.agx import AGXRenderer
from tinygrad.renderer.agx_enc import AGXOps as A, R, enc
from tinygrad.uop.ops import KernelInfo, UOp

def test_offline():
  out, x = (UOp.param(i, dtypes.int, 1) for i in range(2))
  sink = out[0].store(x[0].load()+1).sink(arg=KernelInfo(name="add"))
  with patch.dict(sys.modules, {"tinygrad.runtime.ops_metal":None, "tinygrad.runtime.autogen.metal":None, "tinygrad.runtime.support.agx":None}):
    lib = to_program(sink, AGXRenderer(Target(device="METAL"))).src[-1].arg
  gprs, spill = struct.unpack_from("<II", lib)
  assert 0 < gprs <= 96 and spill == 0 and lib[8:].endswith(bytes.fromhex("0e000000"))

# Keep the compiler bytes visible. Clear its scheduling hints and embedded waits for our explicit WAITs.
def apple(hexstr:str, *clear:int) -> bytes:
  raw = bytearray.fromhex(hexstr)
  for bit in clear: raw[bit//8] &= ~(1 << (bit%8))
  return bytes(raw)

def test_registers():
  assert enc(A.MOV, R(84), R(55)) == apple("4b6f4700021000000000")
  assert enc(A.MOVI, R(74), 0x16161616) == apple("ac960a161808b000")
  assert enc(A.GETSR, R(0), 0x9c) == apple("0c9c110660000000", 37, 38)
  assert enc(A.SLD, R(45), 78) == apple("dc9c890102000000", 19)
  assert enc(A.SST, R(65), 65) == apple("1b030700221100000000")

def test_memory():
  # Apple loads the argument on slot 5. We use slot 1.
  assert enc(A.LD, R(0,8), None, None, bytes=4, count=2) == apple("6700540000000000590100400200", 70, 72)
  assert enc(A.LD, R(7), R(3,8), R(5), bytes=4) == apple("6700540e03052000110800406600")
  assert enc(A.ST, R(8), R(3,8), R(1), bytes=4) == apple("e700541003012100110200901900", 48)
  # Argument 256 needs an index register. MOVI r80, 512 then LD r80:r81, u0:u1, r80.
  assert enc(A.LD, R(80,8), None, None, bytes=4, count=2, off=2048).hex() == "0c804a0008000000670054a000502000190800404600"

def test_integer():
  assert enc(A.AND, R(66), R(46), R(45)) == apple("2b5d075b001000000000")
  assert enc(A.OR, R(65), R(29), R(28)) == apple("1b3b0739021800000000")
  assert enc(A.XOR, R(65), R(41), R(40)) == apple("1b530651021800000000")
  assert enc(A.IADD, R(4), R(87), R(5)) == apple("9f015408025c2ba81105", 49)
  assert enc(A.IMUL, R(43), R(40), R(39)) == apple("9f00545602a03a01d0200a00", 49)
  assert enc(A.SHL, R(2), R(85), R(2)) == apple("2700540402541100f0120500", 73)
  assert enc(A.SHR, R(2), R(12), 7) == apple("a700540402301e00f0100100", 49)
  assert enc(A.ASR, R(1), R(12), 3) == apple("a701540202300e386200", 49)
  assert enc(A.ASR, R(6), R(12), R(1)) == apple("a701540c02300a1ce200", 49, 58)

def test_float():
  assert enc(A.FADD, R(17), R(65), R(66)) == apple("190344850005", 31)
  assert enc(A.FMUL, R(80), R(13), R(14)) == apple("091b451d0010")
  assert enc(A.FRCP, R(4,2), R(2,2)) == apple("af005408020802463000", 49)
  assert enc(A.FTRUNC, R(8), R(3)) == apple("2f005410020c92400600", 49)
  assert enc(A.FADD, R(2,2), R(8,2), R(0,2)) == apple("201004000000")
  assert enc(A.FMUL, R(5,2), R(3,2), R(0,2)) == apple("540605000000", 2)
  assert enc(A.FRCP, R(10), R(22)) == apple("af005414035800482000", 32)
  assert enc(A.FTRUNC, R(1,2), R(0,2)) == apple("2f0054030202ac600600", 24, 41, 53)
  assert enc(A.CVT, R(0), R(0,2), "f32", "f16") == apple("09001c8100c2", 19, 46, 47)
  assert enc(A.CVT, R(76,2), R(67), "f16", "f32") == apple("c1071c810013", 19)
  assert enc(A.CVT, R(6), R(3,2), "i32", "f16") == apple("2717540c020c8e480300", 12, 49)
  assert enc(A.CVT, R(7), R(3,2), "u32", "f16") == apple("2707540e020c8e080200", 49)
  assert enc(A.CVT, R(1,2), R(1), "f16", "u32") == apple("a70754020304a820", 32, 53)
  for dst, src, raw in (("i32","f32","270756000200b4480300"), ("u32","f32","270756000200b4080200"),
                        ("f32","i32","a70756000200ac60"), ("f32","u32","a70756000200ac20")):
    assert enc(A.CVT, R(0), R(0), dst, src) == apple(raw, 17, 53)

def test_control():
  assert enc(A.SELI, R(3,2), R(12), R(13), 1, 0, cmp="lt", signed=True) == apple("3299059b228107002080", 15, 31)
  assert enc(A.SELF, R(0,2), R(1), R(2), 1, 0, cmp="lt", signed=False) == apple("02830585228103002080", 15, 31)
  assert enc(A.SELI, R(2), R(4), R(5), R(4), R(6), cmp="lt", signed=True) == apple("2209078b02080700800c", 31, 71)
  assert enc(A.ICMP, 0, R(3), R(1), cmp="eq", signed=False) == apple("0a072303060007000000")
  assert enc(A.IF) == apple("0f055401")
  assert enc(A.LOOP_PUSH) == apple("0f05541a")
  assert enc(A.WHILE) == apple("8f045402")
  assert enc(A.JMP_ANY, -44) == apple("0f0054d4ffffffffff00")
  assert enc(A.POP, count=2) == apple("0f0604020000")
  assert enc(A.WAIT) == apple("0604")
  assert enc(A.STOP) == apple("0e000000")
