import unittest
import numpy as np
from tinygrad import Context, Device, Tensor, TinyJit, Variable, dtypes
from tinygrad.dtype import AddrSpace
from tinygrad.renderer.agx import AGXRenderer
from tinygrad.uop.ops import KernelInfo, UOp

@unittest.skipUnless(isinstance(Device.default.renderer, AGXRenderer), "requires DEV=METAL:AGX")
class TestAGX(unittest.TestCase):
  def test_divmod(self):
    for dt in (np.int8, np.uint8, np.int16, np.uint16, np.int32, np.uint32):
      with self.subTest(dtype=dt):
        lo, hi = np.iinfo(dt).min, np.iinfo(dt).max
        vals = [lo, lo+1, 0, 1, 2, 3, hi//2+1, hi-1, hi] + ([-3, -1] if lo else [])
        a, b = np.repeat(vals, len(vals)), np.tile(vals, len(vals))
        x, y = Tensor(a.astype(dt)), Tensor(b.astype(dt))
        q = (abs(a) // np.maximum(abs(b), 1)) * np.sign(a) * np.sign(b)
        np.testing.assert_array_equal(x.div(y, rounding_mode="trunc").numpy(), q.astype(dt))
        np.testing.assert_array_equal(x.fmod(y).numpy(), (a - b*q).astype(dt))

  def test_many_pointers(self):
    inputs = np.arange(20*4*37, dtype=np.int32).reshape(20, 4, 37)
    xs = [Tensor(a).realize() for a in inputs]
    np.testing.assert_array_equal(sum(xs[1:], xs[0]).numpy(), inputs.sum(axis=0))
    with Context(NOOPT=1):
      np.testing.assert_array_equal(sum(xs[1:], xs[0]).sum(axis=1).numpy(), inputs.sum(axis=(0,2)))

  def test_large_args(self):
    # The offset of an argument beyond the first 256 pointers doesn't fit in the load.
    xs = [Tensor([i], dtype=dtypes.int).realize() for i in range(260)]
    self.assertEqual(sum(xs[1:], xs[0]).tolist(), [sum(range(len(xs)))])

  def test_scalar_args(self):
    # The argument buffer is uint8, so a uint8 argument needs no BITCAST.
    def fxn(out:UOp, a:UOp, b:UOp) -> UOp:
      i = UOp.range(4, 0)
      return out[i].store(a.cast(dtypes.int)*b.cast(dtypes.int)+i).end(i).sink(arg=KernelInfo(name="scalars", opts_to_apply=()))
    a, b = (Tensor(Variable(n, 0, 200, dt).bind(v)) for n,dt,v in (("a", dtypes.uint8, 200), ("b", dtypes.int, 7)))
    self.assertEqual(Tensor.custom_kernel(Tensor([-1]*4).realize(), a, b, fxn=fxn)[0].tolist(), [1400, 1401, 1402, 1403])

  def test_bool_arg(self):
    # The registers are full of other values before the bool is loaded.
    def fxn(out:UOp, x:UOp, b:UOp) -> UOp:
      vals = [x[i].load() for i in range(100)]
      st = out[0].store(sum(vals))
      for v in vals[:60]: st = out.after(st)[1].store(v)
      st = out.after(st)[2].store(b.cast(dtypes.int) + b.where(UOp.const(100), UOp.const(200)))
      return st.sink(arg=KernelInfo(name="bool_arg", opts_to_apply=()))
    x = Tensor([-(1<<24)+i*65537 for i in range(100)], dtype=dtypes.int).realize()
    for v in (0, 1):
      out = Tensor.custom_kernel(Tensor([0]*3).realize(), x, Tensor(Variable("b", 0, 1, dtypes.bool).bind(v)), fxn=fxn)[0]
      self.assertEqual(out.tolist()[2], (200, 101)[v])

  def test_bitcast_buffer(self):
    def fxn(out:UOp, x:UOp) -> UOp:
      i = UOp.range(4, 0)
      return out[i].store(x.bitcast(dtypes.int)[i].load()).end(i).sink(arg=KernelInfo(name="bitcast", opts_to_apply=()))
    x = np.arange(16, dtype=np.uint8)
    out = Tensor.custom_kernel(Tensor([0]*4).realize(), Tensor(x).realize(), fxn=fxn)[0]
    self.assertEqual(out.tolist(), x.view(np.int32).tolist())

  def test_dynamic_register_index(self):
    def fxn(out:UOp) -> UOp:
      i = UOp.range(2, 0)
      a = UOp.placeholder((2,), dtypes.int, 0, AddrSpace.REG)
      v = a.after(a[0].store(4), a[1].store(5))[i].load()
      return out[i].store(v).end(i).sink(arg=KernelInfo(name="dynamic_index", opts_to_apply=()))
    with self.assertRaisesRegex(NotImplementedError, "constant register array indices"):
      Tensor.custom_kernel(Tensor.empty(2, dtype=dtypes.int), fxn=fxn)[0].realize()

  def test_unsupported_barrier(self):
    def fxn(out:UOp) -> UOp: return out[0].store(1).barrier().sink(arg=KernelInfo(name="barrier", opts_to_apply=()))
    with self.assertRaisesRegex(NotImplementedError, "AGX cannot render Ops.BARRIER"):
      Tensor.custom_kernel(Tensor.empty(1, dtype=dtypes.int), fxn=fxn)[0].realize()

  def test_gated_register(self):
    def fxn(out:UOp, x:UOp) -> UOp:
      i = UOp.range(8, 0)
      acc = UOp.placeholder((1,), dtypes.int, 0, AddrSpace.REG)
      a = acc.after(acc[0].store(10), i)
      st = a[UOp.const(0).valid(x[i] < 4)].store(a[0].load() + x[i])
      v = acc.after(st)[UOp.const(0).valid(x[i] < 6)].load()
      return out[i].store(v + x[i]).end(i).sink(arg=KernelInfo(name="gated_reg", opts_to_apply=()))
    out = Tensor.custom_kernel(Tensor([-1]*8).realize(), Tensor(list(range(1,9))).realize(), fxn=fxn)[0]
    self.assertEqual(out.tolist(), [12, 15, 19, 20, 21, 6, 7, 8])

  def test_divergent_spills(self, N=96):
    # Each lane leaves the loops at a different point. Values and pointers used on both sides must survive even zero trips.
    def fxn(out:UOp, x:UOp, *bufs:UOp) -> UOp:
      lane = UOp.special(32, "lidx0")
      i = UOp.range(lane%4, 0)
      j = UOp.range(i+1, 1)
      vals = [x[lane*N+k].load() for k in range(N)]
      acc = UOp.placeholder((1,), dtypes.int, 0, AddrSpace.REG)
      a = acc.after(acc[0].store(sum(vals)), i, j)
      q = sum(b[lane+j] for b in bufs) // x[lane*N+i+j]
      end = a[0].store(a[0].load()+q).end(j, i)
      tail = sum(k*v for k,v in enumerate(vals)) + sum(b[lane] for b in bufs)
      return out[lane].store(acc.after(end)[0].load()+tail).sink(arg=KernelInfo(name="divergent", opts_to_apply=()))

    @TinyJit
    def run(x, *bufs): return Tensor.custom_kernel(Tensor.empty(32, dtype=dtypes.int), x, *bufs, fxn=fxn)[0].realize()
    rng = np.random.default_rng(1)
    for _ in range(4):
      x = rng.integers(1, 100, (32,N), np.int32)
      bufs = rng.integers(1, 100, (12,34), np.int32)
      b = bufs.sum(0)
      want = x @ np.arange(1,N+1) + b[:32]
      for lane in range(32):
        for i in range(lane%4):
          for j in range(i+1): want[lane] += b[lane+j] // x[lane,i+j]
      np.testing.assert_array_equal(run(Tensor(x.flatten()).realize(), *(Tensor(v).realize() for v in bufs)).numpy(), want)

  def test_gated_store_spilled_value(self, N=120):
    # every value is live at once, then stored under a gate and used again right after
    def fxn(g:UOp, out:UOp, x:UOp) -> UOp:
      i = UOp.range(8, 0)
      vals = [x[i*N+j] for j in range(N)]
      st = out[i*(N+1)+N].store(sum(v*(j+1) for j,v in enumerate(vals)))
      for j,v in enumerate(vals): st = out.after(g.after(st)[(i*N+j).valid((i%2).eq(0))].store(v))[i*(N+1)+j].store(v)
      return st.end(i).sink(arg=KernelInfo(name="gated_store", opts_to_apply=()))
    x = np.arange(8*N, dtype=np.int32).reshape(8, N)
    g, out = Tensor.custom_kernel(Tensor([-1]*(8*N)).realize(), Tensor([-1]*(8*(N+1))).realize(), Tensor(x.flatten()).realize(), fxn=fxn)[:2]
    np.testing.assert_array_equal(g.numpy().reshape(8, N), np.where(np.arange(8)[:,None]%2 == 0, x, -1))
    np.testing.assert_array_equal(out.numpy().reshape(8, N+1), np.column_stack((x, x @ np.arange(1,N+1))))

  def test_half_to_int(self):
    for dt in dtypes.int8s + dtypes.int16s + dtypes.int32s:
      vals = [0., 1., 2.75, 100.5] + ([-1.75, -127.] if dt in dtypes.sints else [254., 255.])
      self.assertEqual(Tensor(vals, dtype=dtypes.half).realize().cast(dt).tolist(), list(map(int, vals)))

if __name__ == "__main__": unittest.main()
