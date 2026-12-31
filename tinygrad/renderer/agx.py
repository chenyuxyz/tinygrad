import struct
from tinygrad.dtype import AddrSpace, DType, bitcast, dtypes
from tinygrad.helpers import panic
from tinygrad.renderer.agx_enc import AGXOps as A, R, enc
from tinygrad.renderer.x86 import ISARenderer, LinearContext, is_imm, regs, rdef, vdef, vreg
from tinygrad.uop.ops import GroupOp, Ops, PatternMatcher, UOp, UPat

# Disjoint banks so a live pointer never aliases a scalar.
GPR = tuple(UOp.placeholder((1,), dtypes.uint, i, AddrSpace.REG) for i in range(80))
PAIR = tuple(UOp.placeholder((1,), dtypes.uint64, i, AddrSpace.REG) for i in range(80,96,2))

def idiv(x:UOp) -> UOp:
  a, b = x.src
  # Take magnitudes in uint32 so even INT_MIN is representable.
  r, d = a.cast(dtypes.uint), b.cast(dtypes.uint)
  if x.dtype in dtypes.sints: r, d = (a < 0).where(-r, r), (b < 0).where(-d, d)
  q = UOp.const(0, dtypes.uint)
  for i in reversed(range(x.dtype.bitsize)):
    # Compare before shifting d left. The selected subtraction can never overflow.
    skip = (r >> i) < d
    r = skip.where(r, r + (-d << i))
    q = skip.where(q, q | (1 << i))
  if x.dtype in dtypes.sints: q = ((a < 0) ^ (b < 0)).where(-q, q)
  return q.cast(x.dtype)

# Integer values are extended to 32 bits, bool is 0 or 1 and half uses only the low 16 bits.
def extend(x:UOp) -> UOp:
  if x.dtype not in dtypes.int8s+dtypes.int16s: return x
  n = UOp.const(32-x.dtype.bitsize)
  return x.ins(A.SHL, n).ins(A.ASR if x.dtype in dtypes.sints else A.SHR, n)

def convert(x:UOp) -> UOp:
  s, dt = x.src[0], x.dtype
  if s.op is Ops.CONST:
    val = bitcast(s.val, dt, dtypes.uint16 if dt is dtypes.half else dtypes.uint) if dt in dtypes.floats else int(s.val)
    return UOp.const(val & 0xffffffff).ins(A.MOVI, dtype=dt)
  op = A.CVT if x.op is Ops.CAST and (s.dtype in dtypes.floats or dt in dtypes.floats) else A.MOV
  return extend(s.ins(op, dtype=dt))

def alu(x:UOp) -> UOp:
  a, *rest = x.src
  if x.op in GroupOp.Comparison:
    cmp = UOp.const(int(x.op is Ops.CMPLT))
    t, f = (0,1) if x.op is Ops.CMPNE else (1,0)
    return a.ins(A.SELF if a.dtype in dtypes.floats else A.SELI, *rest, UOp.const(t), UOp.const(f), cmp, dtype=dtypes.bool)
  if x.op is Ops.WHERE: return a.ins(A.SELI, UOp.const(0), rest[1], rest[0], UOp.const(0), dtype=x.dtype)
  if x.dtype in dtypes.floats: op = {Ops.ADD:A.FADD, Ops.MUL:A.FMUL, Ops.RECIP:A.FRCP, Ops.TRUNC:A.FTRUNC}[x.op]
  else:
    op = {Ops.ADD:A.IADD, Ops.MUL:A.IMUL, Ops.AND:A.AND, Ops.OR:A.OR, Ops.XOR:A.XOR, Ops.SHL:A.SHL,
          Ops.SHR:A.ASR if x.dtype in dtypes.sints else A.SHR}[x.op]
    if op in (A.SHL, A.SHR, A.ASR) and is_imm(rest[0]): rest[0] = rest[0].src[0]
  return extend(a.ins(op, *rest, dtype=x.dtype))

def memory(x:UOp) -> UOp:
  addr, *args = x.src
  base, idx = addr.src
  if base.addrspace is AddrSpace.REG:
    if not is_imm(idx): raise NotImplementedError("AGX requires constant register array indices")
    buf = base.without_after.src[idx.val]
    base = buf.after(*base.src[1:]) if base.op is Ops.AFTER else buf
    # A register has no address, so the gate selects the value.
    old = base.ins(A.MOV)
    if x.op is Ops.LOAD: return args[1].where(old, args[0]) if args else old
    val = args[1].where(args[0], old) if len(args) == 2 else args[0]
    return UOp(Ops.NOOP).after(val.after(base).ins(A.MOV, regs=(vreg(buf.arg.slot, buf.dtype, GPR),)))
  if base.op is Ops.BITCAST: base = base.src[0]
  if base.op is Ops.PARAM:
    # Packed args, with an immediate byte offset from u0:u1. A bool is loaded as uint8, a narrow load leaves the high half of its register alone.
    assert x.op is Ops.LOAD
    dt = dtypes.uint8 if x.dtype is dtypes.bool else x.dtype
    return extend(UOp(Ops.NOOP).ins(A.LD, UOp.const(idx.val*dt.itemsize), dtype=dt))
  if x.op is Ops.STORE: return base.ins(A.ST, idx, *args, dtype=dtypes.void)
  # An invalid address must never be dereferenced, even if the result is discarded.
  if args: idx = args[1].where(idx, UOp.cconst(0, idx.dtype))
  val = extend(base.ins(A.LD, idx, dtype=x.dtype))
  return args[1].where(val, args[0]) if args else val

pre_isel = PatternMatcher([
  (UPat(Ops.BUFFER, name="x"), lambda ctx,x: UOp.stack(*(UOp.placeholder((1,), x.dtype, next(ctx), AddrSpace.REG) for _ in range(x.max_numel())))
    if x.addrspace is AddrSpace.REG and x.arg.slot >= 0 else None),
])

isel = PatternMatcher([
  (UPat(Ops.REFPARAM, name="x"), lambda x: x.src[1]),
  (UPat(Ops.SPECIAL, name="x"), lambda x: UOp.const((0x9c if x.arg[0]=="g" else 0xa4)+int(x.arg[-1])).ins(A.GETSR, dtype=x.dtype)),
  (UPat((Ops.LOAD,Ops.STORE), name="x"), memory),
  (UPat((Ops.CAST,Ops.BITCAST), name="x"), convert),
  (UPat(GroupOp.ALU, name="x"), alu),
])

def control(op:A) -> UOp: return UOp(Ops.NOOP).ins(op)

def alloc_vregs(ctx:LinearContext, x:UOp) -> tuple[UOp, list[UOp]]:
  if x.dtype is not dtypes.void and vdef(x) is None:
    dst = vreg(next(ctx.vregs), x.dtype, PAIR if x.dtype is dtypes.uint64 else GPR)
    x = x.src[1].ins(x.body.arg.code, *x.src[2:], dtype=x.dtype, regs=(dst,))
  return x, [x]

# RANGE fills run before LOOP_PUSH. END fills restore live-ins for the next test before JMP_ANY.
# A lane masked out by WHILE keeps its registers until POP.
def lower_range(ctx:LinearContext, x:UOp) -> tuple[UOp, list[UOp]]:
  idx = UOp.const(0).ins(A.MOVI, dtype=x.dtype, regs=(vreg(next(ctx.vregs), x.dtype, GPR),))
  cmp = idx.ins(A.ICMP, x.src[0], UOp.const(1), dtype=dtypes.void)
  return idx.after(x), [idx, x, control(A.LOOP_PUSH), cmp, control(A.WHILE)]

def lower_end(x:UOp, c:UOp) -> tuple[UOp, list[UOp]]:
  inc = c.ins(A.IADD, UOp.const(1), regs=regs(c.src[0]))
  end = x.replace(src=(x.src[0], c.src[1]))
  return end, [inc, end]

pre_regalloc = PatternMatcher([
  (UPat(Ops.CALL, name="x"), alloc_vregs),
  (UPat(Ops.RANGE, name="x"), lower_range),
  (UPat(Ops.END, src=(UPat(), UPat(Ops.AFTER, name="c")), name="x"), lower_end),
])

def expand(x:UOp) -> tuple[UOp, list[UOp]]:
  op, src = x.body.arg.code, x.src_without_body
  # Only the store may run under IF. Its operands must be filled for every lane, even those with the gate off.
  if op is A.ST and len(src) == 4:
    base, idx, val, gate = src
    cmp = gate.ins(A.ICMP, UOp.const(1), UOp.const(0), dtype=dtypes.void)
    return x, [cmp, control(A.IF), base.ins(A.ST, idx, val, dtype=dtypes.void), control(A.POP)]
  # Spill slots and register numbers both count 32-bit words.
  if op in (A.SLD, A.SST):
    data = rdef(x if op is A.SLD else src[0])
    ret = []
    for i in range(data.dtype.itemsize//4):
      word = UOp.placeholder((1,), dtypes.uint, data.arg.slot+i, AddrSpace.REG)
      slot = UOp.const(src[-1].val+i)
      ins = slot.ins(A.SLD, dtype=dtypes.uint, regs=(word,)) if op is A.SLD else word.ins(A.SST, slot, dtype=dtypes.void)
      ret.extend([ins, control(A.WAIT)])
    return x, ret
  return x, [x, control(A.WAIT)] if op in (A.GETSR, A.LD) else [x]

post_regalloc = PatternMatcher([
  (UPat(Ops.SINK, name="x"), lambda x: (x, [control(A.STOP)])),
  (UPat(Ops.END, name="x"), lambda x: (x, [control(A.JMP_ANY), UOp.const(2).ins(A.POP, dtype=dtypes.void)])),
  (UPat(Ops.CALL, name="x"), expand),
  (UPat((Ops.NOOP, Ops.BUFFER, Ops.STACK, Ops.CONST, Ops.CAST, Ops.RANGE, Ops.AFTER), name="x"), lambda x: (x, [])),
  (UPat(GroupOp.All-{Ops.CALL}, name="x"), lambda x: panic(NotImplementedError, f"AGX cannot render {x.op}")),
])

def reg(x:UOp) -> R: return R(rdef(x).arg.slot, 8 if x.dtype is dtypes.uint64 else 2 if x.dtype is dtypes.half else 4)
def typename(dt:DType) -> str:
  return ("f16" if dt is dtypes.half else "f32") if dt in dtypes.floats else ("i32" if dt in dtypes.sints else "u32")

def instruction(u:UOp):
  op, src = u.body.arg.code, u.src_without_body
  dst:tuple[R, ...] = () if u.dtype is dtypes.void else (reg(u),)
  if op is A.LD and src[0].op is Ops.NOOP:
    return op, (dst[0], None, None), dict(off=src[1].val, bytes=min(4,u.dtype.itemsize), count=2 if u.dtype is dtypes.uint64 else 1)
  if op in (A.LD, A.ST):
    data = u if op is A.LD else src[2]
    return op, (R(rdef(data).arg.slot), reg(src[0]), reg(src[1])), dict(bytes=data.dtype.itemsize)
  args = tuple(s.val if s.op is Ops.CONST else reg(s) for s in src if s.op is not Ops.NOOP)
  if op is A.POP: return op, (), dict(count=args[0] if args else 1)
  if op in (A.SELI, A.SELF, A.ICMP):
    return op, (dst or (0,))+args[:-1], dict(cmp="lt" if args[-1] else "eq", signed=src[0].dtype in dtypes.sints)
  if op is A.CVT: return op, dst+args+(typename(u.dtype), typename(src[0].dtype)), {}
  return op, dst+args, {}

class AGXRenderer(ISARenderer):
  device = "METAL"
  packed_args, supports_float4, has_shared = True, False, False
  shared_max = 0  # the grouping heuristic checks shared_max even with has_shared=False
  pre_isel_matcher, isel_matcher = pre_isel, isel
  pre_regalloc_matcher, post_regalloc_matcher = pre_regalloc, post_regalloc
  code_for_op = {op:lambda: None for op in (Ops.AND, Ops.OR, Ops.SHL, Ops.SHR, Ops.CMPLT, Ops.CMPNE)}
  extra_matcher = PatternMatcher([
    (UPat(Ops.TRUNCDIV, name="x"), idiv),
    (UPat(Ops.TRUNCMOD, src=(UPat.var("x"), UPat.var("y"))), lambda x,y: x - y * x.alu(Ops.TRUNCDIV, y)),
  ])
  def supported_dtypes(self): return {dtypes.bool, dtypes.half, dtypes.float, *dtypes.int8s, *dtypes.int16s, *dtypes.int32s}

  def spill(self, spill_slot:int, x:UOp) -> UOp: return x.ins(A.SST, UOp.const(spill_slot//4), dtype=dtypes.void)
  def fill(self, spill_slot:int, x:UOp) -> UOp: return UOp.const(spill_slot//4).ins(A.SLD, dtype=x.dtype, regs=(rdef(x),))

  def asm(self, prg:UOp) -> bytes:
    binary, loops = bytearray(), list[int]()
    gprs = spill = 0
    for u in prg.src[1].src:
      op, args, mods = instruction(u)
      for a in args:
        if isinstance(a, R): gprs = max(gprs, a.n + (2 if a.size == 8 else 1))
      if op in (A.SLD,A.SST): spill = max(spill, (args[1]+1)*4)
      if op is A.JMP_ANY: args = (loops.pop()-len(binary),)
      binary.extend(enc(op, *args, **mods))
      if op is A.LOOP_PUSH: loops.append(len(binary))
    assert not loops
    return struct.pack("<II", gprs, spill) + binary
