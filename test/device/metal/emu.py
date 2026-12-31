"""DEV=PYTHON:AGX CACHEDB=$(mktemp) python -m pytest -p test.device.metal.emu -n auto test/test_tiny.py"""
import pickle, struct
from unittest.mock import patch
import numpy as np
from tinygrad.device import Program
from tinygrad.dtype import AddrSpace
from tinygrad.helpers import prod, to_mv
from tinygrad.renderer import TinyELF, agx
from tinygrad.renderer.agx_enc import AGXOps as A, R, enc
from tinygrad.runtime import ops_python

class AGXRenderer(agx.AGXRenderer):
  def asm(self, prg):
    # Record the operands at their byte offsets. The assembler resolves jumps and sizes the register file and spill area.
    code, text = {}, bytearray()
    def record(op, *args, **mods):
      raw = enc(op, *args, **mods)
      code[len(text)] = op, args, mods, len(text)+len(raw)
      text.extend(raw)
      return raw
    with patch.object(agx, "enc", record): lib = super().asm(prg)
    assert lib[8:] == text
    for op,args,_,pc in code.values():
      if op in (A.GETSR,A.LD,A.SLD,A.SST): assert code[pc][0] is A.WAIT, f"missing WAIT after {op}"
    return pickle.dumps((*struct.unpack_from("<II", lib), code))

def fp(x): return x.view(np.float16 if x.dtype == np.uint16 else np.float32)

class AGXProgram(Program):
  def __init__(self, dev, obj:TinyELF, links):
    self.gprs, self.spill, self.code = pickle.loads(obj.lib)
    self.sig = obj.signature

  @np.errstate(all='ignore')
  def __call__(self, *args, global_size=(1,1,1), local_size=(1,1,1), **kw):
    uniform = struct.pack("".join(dt.fmt for _,dt in TinyELF.iter_sig(self.sig)), *args)
    mem = {arg:to_mv(arg,prod(shape)*dt.itemsize) for (_,space,dt,shape),arg in zip(self.sig,args) if space is not AddrSpace.ALU}
    n = prod(global_size)*prod(local_size)
    sr, ids = {}, np.arange(n,dtype=np.uint32)
    for base,dims in ((0xa4,local_size),(0x9c,global_size)):
      for i,d in enumerate(dims):
        sr[base+i], ids = ids%d, ids//d
    r = np.full((self.gprs+self.spill//4,n),0xdeadbeef,dtype=np.uint32)
    def read(a):
      if not isinstance(a,R): return a
      v = r[a.n,active]
      if a.size == 8: return v.astype(np.uint64) | (read(R(a.n+1)).astype(np.uint64)<<32)
      return v.astype(np.uint16) if a.size==2 else v
    active, pc, pred = np.arange(n), 0, None
    stack:list[tuple[np.ndarray,int]] = []
    while True:
      addr = pc
      op,args,m,pc = self.code[addr]
      if op is A.STOP:
        assert not stack
        return None
      if op is A.JMP_ANY:
        if active.size: pc = addr+args[0]
        continue
      if op in (A.IF, A.LOOP_PUSH): stack.append((active, 1 if op is A.IF else 2))
      if op is A.POP:
        active, count = stack.pop()
        assert count == m["count"]
      if op in (A.IF, A.WHILE) and active.size: active = active[pred]
      if not active.size or not args: continue
      d, *src = args
      if op in (A.SST,A.SLD):
        dst, source = (d.n, self.gprs+src[0])[::1 if op is A.SLD else -1]
        r[dst,active] = r[source,active]
        continue
      x,y,*rest = list(map(read,src))+[None,None]
      w = d.size if isinstance(d,R) else 4
      if op is A.LD and x is None:
        high = np.uint32(0xdead0000 if m["bytes"] < 4 else 0)
        for i,v in enumerate(np.frombuffer(uniform, f"u{m['bytes']}", m["count"], m["off"])): r[d.n+i,active] = v | high
        continue
      if op in (A.ST,A.LD):
        assert (x==x[0]).all()
        buf = np.frombuffer(mem[x[0]], dtype=f"u{m['bytes']}")
        if op is A.ST:
          buf[y] = read(d)
          continue
        val, w = buf[y], m["bytes"]
      elif op is A.GETSR: val = sr[x][active]
      elif op in (A.MOV,A.MOVI): val = x
      elif op in (A.SELF,A.SELI,A.ICMP):
        if op is A.SELF: x,y = fp(x),fp(y)
        if m['signed']: x,y = x.view(np.int32),y.view(np.int32) if isinstance(y,np.ndarray) else y
        cond = (x==y) if m['cmp']=='eq' else (x<y)
        if op is A.ICMP:
          pred = cond
          continue
        val = np.where(cond,*rest[:2])
      elif op is A.CVT:
        types = {'f16':np.float16, 'f32':np.float32, 'i32':np.int32, 'u32':np.uint32}
        val = x.view(types[src[2]]).astype(types[src[1]]).view(f"u{w}")
      elif op in (A.FMUL,A.FADD,A.FRCP,A.FTRUNC):
        f = fp(x)
        val = (f*fp(y) if op is A.FMUL else f+fp(y) if op is A.FADD else 1/f if op is A.FRCP else np.trunc(f)).view(f"u{w}")
      elif op is A.ASR: val = (x.view(np.int32) >> y).astype(np.uint32)
      else: val = {A.IADD:np.add,A.IMUL:np.multiply,A.AND:np.bitwise_and,A.OR:np.bitwise_or,A.XOR:np.bitwise_xor,
                   A.SHL:np.left_shift,A.SHR:np.right_shift}[op](x,y)
      # a narrow write leaves the upper half stale
      r[d.n,active] = val | np.uint32(0xdead0000 if w < 4 else 0)

def pytest_configure():
  ops_python.PythonDevice.renderers, ops_python.PythonProgram = [AGXRenderer], AGXProgram
