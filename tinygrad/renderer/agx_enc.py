"""Apple GPU (g16s) compute instructions, in byte order with last-use hints clear."""
# flake8: noqa: E702
from dataclasses import dataclass
from functools import partial
from typing import Callable
from tinygrad.uop import FastEnum, auto

class AGXOps(FastEnum):
  MOV = auto(); MOVI = auto(); GETSR = auto()
  LD = auto(); ST = auto(); SLD = auto(); SST = auto()
  FADD = auto(); FMUL = auto(); FRCP = auto(); FTRUNC = auto()
  IADD = auto(); IMUL = auto(); SHL = auto(); SHR = auto(); ASR = auto()
  AND = auto(); OR = auto(); XOR = auto()
  SELI = auto(); SELF = auto(); CVT = auto(); ICMP = auto()
  IF = auto(); POP = auto(); LOOP_PUSH = auto(); WHILE = auto(); JMP_ANY = auto(); WAIT = auto(); STOP = auto()

@dataclass(frozen=True)
class R:
  n:int  # 32-bit word number, including for low halves
  size:int = 4

A = AGXOps
_D = (4,5,6,7,22,23)
_IMM32 = (*range(8,15),33,34,35,36,42,43,*range(48,60),*range(25,32))

def _pack(template:str, *fields:tuple[int|tuple[int,...], int]) -> bytes:
  word = int.from_bytes(bytes.fromhex(template), 'little')
  for pos, val in fields:
    if isinstance(pos, int): word |= val << pos
    else:  # Split fields list their bits from least to most significant.
      if not 0 <= val < 1<<len(pos): raise ValueError(f"{val} doesn't fit {len(pos)} bits")
      for i, bit in enumerate(pos): word |= ((val>>i)&1)<<bit
  return word.to_bytes(len(template)//2, 'little')

def _src(x:R, pos:int, hi:int) -> tuple[tuple[int,...], int]:
  return ((*range(pos,pos+7),hi), 2*x.n + (x.size==4))

def _alu(template:str, d:R, x:R, y:R) -> bytes:
  return _pack(template, (_D+(44,),d.n), (3,d.size==4), _src(x,8,40), _src(y,24,42))

def _integer(op:A, d:R, x:R, y:R|int) -> bytes:
  reg = isinstance(y,R)
  fields = ((25,d.n), (42,x.n), (50,2*y.n if isinstance(y,R) else y))
  if op is A.IADD: return _pack('9f015400020000a81105' if reg else '9f015400020000281101', *fields)
  # ASR bit 71 selects a register shift amount. Bits 62 and 63 mark last uses.
  if op is A.ASR: return _pack('a701540002000018e200' if reg else 'a7015400020000386200', *fields)
  return _pack('2700540002000000f0100100', *fields, (7,op is A.SHR), (82,reg))

def _memory(op:A, d:R, base:R|None, idx:R|None, *, bytes:int, count:int=1, off:int=0) -> bytes:  # noqa: A002
  # Without a base register the address is the argument pointer in u0:u1.
  # A packed argument beyond the 11-bit byte offset uses the destination as a temporary word index.
  if off >= 2048:
    r = R(d.n)
    return enc(A.MOVI,r,off//bytes) + _memory(op,d,base,r,bytes=bytes,count=count)
  layout = {1:33,2:1,4:17}[bytes] + 8*(count-1)
  h = 2 if op is A.ST else 0
  return _pack('e700540000000000000000100000' if h else '6700540000000000000000400000',
               (25,d.n), (32,base.n if base else 0), (101-h,base is not None), (40,idx.n if idx else 0), (53,idx is not None),
               (64,layout), (75-h,idx is not None), (77-h,off), (97-h,bytes.bit_length() if idx else 1), (102-h,idx is not None))

# Comparisons and selects use only 0/1 immediates. The first two bits in each immediate field select literal mode.
def _select(a:R|int, pos:int):
  if isinstance(a,R): return ((*range(pos+1,pos+7), pos-2),a.n)
  return ((pos-3,pos+7,pos),3+4*a)

def _compare(op:A, d:R|int, x:R, y:R|int, *sel:R|int, cmp:str, signed:bool) -> bytes:
  cond = (8 if cmp=='eq' else 3) if op is A.SELF else (15 if cmp=='eq' else 7 if signed else 5)
  rhs = _src(y,24,58) if isinstance(y,R) else ((31,57,52),3+4*y)
  fields = (((48,49,50,34),cond), _src(x,8,56), rhs)
  if op is A.ICMP: return _pack('0a002300020000000000', *fields)
  assert isinstance(d,R)
  return _pack('02000500020000000000', *fields, (_D+(60,),d.n), (17,d.size==4), _select(sel[0],40), _select(sel[1],72))

def _cvt(d:R, x:R, dst:str, src:str) -> bytes:
  # Float width conversion is a mixed-width add of -0.0.
  if dst[0]==src[0]=='f': return _pack('010014810002', (_D+(44,),d.n), (3,d.size==4), _src(x,8,40))
  signed = 'i32' in (dst,src)
  if src[0]=='f': return _pack('27075400020084080200', (25,d.n), (42,x.n), (51,x.size//2), (62,signed), (64,signed))
  return _pack('a707540002008820', (25,d.n), (42,x.n), (50,d.size==4), (62,signed))

_encoders:dict[A, Callable[..., bytes]] = {
  A.MOV: lambda d,x: _pack('03000700020000000000', (_D+(44,),d.n), (3,d.size==4), _src(x,8,40)),
  A.MOVI: lambda d,v: _pack('0480020000000000', (_D+(19,),d.n), (3,d.size==4), (_IMM32,v)),
  A.GETSR: lambda d,s: _pack('0c00110600000000', (_D+(60,),d.n), (8,s)),
  A.LD: partial(_memory,A.LD), A.ST: partial(_memory,A.ST),
  A.SLD: lambda d,s: _pack('0c80010100000000', (_D+(60,),d.n), ((*range(9,15),33,34,35,36,42,43,48),s)),
  A.SST: lambda x,s: _pack('0b010700220000000000', (_D+(44,50,51,52,53,67,68),s), ((*range(9,15),40),x.n)),
  A.AND: partial(_alu,'03000700000000000000'), A.OR: partial(_alu,'03000700020800000000'), A.XOR: partial(_alu,'03000600020800000000'),
  A.FADD: lambda d,x,y: _alu('010004000000' if d.size==4 else '000004000000',d,x,y),
  A.FMUL: lambda d,x,y: _alu('010005000000' if d.size==4 else '000005000000',d,x,y),
  A.FRCP: lambda d,x: _pack('af005400020000482000' if d.size==4 else 'af005400020000463000', (25,d.n), (42,x.n)),
  A.FTRUNC: lambda d,x: _pack('2f005400020090400600' if d.size==4 else '2f00540002008c600600', (25,d.n), (42,x.n)),
  A.IADD: partial(_integer,A.IADD),
  A.IMUL: lambda d,x,y: _pack('9f00540002000000d0200a00', (25,d.n), (42,x.n), (51,y.n)),
  A.SHL: partial(_integer,A.SHL), A.SHR: partial(_integer,A.SHR), A.ASR: partial(_integer,A.ASR),
  A.SELI: partial(_compare,A.SELI), A.SELF: partial(_compare,A.SELF), A.ICMP: partial(_compare,A.ICMP),
  A.CVT: _cvt,
  A.IF: lambda: bytes.fromhex('0f055401'), A.WHILE: lambda: bytes.fromhex('8f045402'),
  A.LOOP_PUSH: lambda: bytes.fromhex('0f05541a'), A.POP: lambda count: _pack('0f0604000000', (24,count)),
  A.JMP_ANY: lambda delta: _pack('0f005400000000000000', (24,delta & ((1<<48)-1))),
  A.WAIT: lambda: bytes.fromhex('0604'), A.STOP: lambda: bytes.fromhex('0e000000'),
}

def enc(op:AGXOps, *args, **mods) -> bytes: return _encoders[op](*args, **mods)
