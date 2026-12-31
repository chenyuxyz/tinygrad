import functools, struct

# Apple's compiler makes the container once, as an MTLBinaryArchive with one function: air64, then applegpu_g16s. pack puts our code in it.
# The volatile array makes it include both spill sizes in the FlatBuffer.
NAME = "agx"
SRC = f"""#include <metal_stdlib>
using namespace metal;
kernel void {NAME}(device uchar* args [[buffer(0)]], uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {{
  device uint *out = (device uint*)*(device ulong*)args;
  volatile uint a[32];
  a[lid.x] = gid.x;
  out[lid.x] = a[lid.x];
}}"""

def _u32(b:bytes, pos:int) -> int: return struct.unpack_from("<I", b, pos)[0]
def _field(b:bytes, table:int, index:int) -> int:
  off = struct.unpack_from("<H", b, table-_u32(b, table)+4+2*index)[0]
  assert off, f"missing AGX metadata field {index}"
  return table+off

@functools.cache
def _layout(b:bytes) -> tuple[int, int, int, int, list[int]]:
  cpu, subtype, gpu = struct.unpack_from(">3I", b, 28)
  if (cpu, subtype) != (0x1000013, 0x1d3): raise RuntimeError(f"AGX needs an applegpu_g16s GPU, this one is {cpu:#x} {subtype:#x}")
  # __TEXT,__compute is a Mach-O with one LC_SEGMENT_64, then LC_SYMTAB. The preamble is at 0 in its __text, the kernel at 0x40.
  obj = gpu + _u32(b, b.index(b"__compute\0", gpu)+48)
  text, sym = obj+32+72, obj+32+_u32(b, obj+36)
  code, md = (obj+_u32(b, s+48) for s in (text, text+80))
  symbols = obj + _u32(b, sym+8)
  assert b[text:text+6] == b"__text" and b[text+96:text+110] == b"__GPU_METADATA" and [_u32(b, symbols+off) for off in (8,24)] == [64,0]
  def target(pos:int) -> int: return pos+_u32(b, pos)
  info = target(_field(b, target(md), 0))
  return gpu, obj, text, code, [_field(b, info, j) for j in (0,14,41)]  # GPR words, two copies of the spill bytes

def pack(donor:bytes, lib:bytes) -> bytes:
  gpu, obj, section, code, fields = _layout(donor)
  gprs, spill = struct.unpack_from("<II", lib)
  # Our code goes to the end of the file, behind a copy of the preamble that binds the argument pointer to u0:u1.
  b = bytearray(donor + donor[code:code+64] + lib[8:])
  struct.pack_into(">I", b, 40, len(b)-gpu)
  for pos, val in zip((*fields, section+40, section+48), (gprs, spill, spill, len(b)-len(donor), len(donor)-obj)): struct.pack_into("<I", b, pos, val)
  return bytes(b)
