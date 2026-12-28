"""Experimental stepping of a subset of worlds.

The persistent state is the MuJoCo integration state. A paused world keeps its time, inputs
and warm start. Temporary quantities such as contacts are only valid on the workspace that
was stepped. Recompute derived quantities before observing the entire batch. Neither path
updates a renderer, an external Newton state or application-owned counters.
"""

import copy
import operator

import mujoco
import numpy as np
import warp as wp

from mujoco_warp._src import collision_driver
from mujoco_warp._src import forward
from mujoco_warp._src import io
from mujoco_warp._src import types


def _validate(m, d):
  if m.opt.enableflags & types.EnableBit.SLEEP or m.nhistory or m.nflex:
    raise ValueError("world selection requires rigid bodies without sleep or history")
  if m.opt.integrator == types.IntegratorType.RK4 or any(v is not None for v in vars(m.callback).values()):
    raise ValueError("world selection does not support RK4 or callbacks")
  if d.qpos.device != m.geom_pos.device or d.qpos.shape != (d.nworld, m.nq) or d.qvel.shape != (d.nworld, m.nv):
    raise ValueError("incompatible model and data")


@wp.kernel
def _mask_geometry(
  active: wp.array[bool],
  enabled: wp.array2d[wp.uint8],
  count: wp.array[int],
  masked: wp.array2d[wp.uint8],
  masked_count: wp.array[int],
):
  row, geom = wp.tid()
  value = wp.uint8(0)
  if active[row]:
    value = wp.uint8(1)
    if enabled:
      value = enabled[row, geom]
  masked[row, geom] = value
  if count and geom == 0:
    masked_count[row] = wp.where(active[row], count[row], 0)


class MaskedStep:
  """Keep the original world indices and mask contacts, solver iterations and integration.

  Kinematics, unconstrained dynamics and solver setup still run at the original width. The
  original geometry mask stays intact. In-place updates are visible on the next step.
  """

  def __init__(self, m: types.Model, d: types.Data, active: wp.array):
    """Bind a contiguous device bool vector with one entry per world, true to advance."""
    _validate(m, d)
    if active.shape != (d.nworld,) or active.dtype != wp.bool or active.device != d.qpos.device or not active.is_contiguous:
      raise ValueError("active must be a contiguous bool vector on the same device as data")
    self._enabled, _, self._count, _ = collision_driver._validate_simpool_masks(m, d.nworld)
    self.model = copy.copy(m)
    self.data = copy.copy(d)
    self.data._world_active = active
    self.model.simpool_geom_enabled = wp.empty((d.nworld, m.ngeom), dtype=wp.uint8, device=active.device)
    self._masked_count = None
    if self._count is not None:
      self._masked_count = wp.empty_like(self._count)
      self.model.simpool_enabled_count = self._masked_count

  def step(self):
    """Advance active worlds once. Update the bound mask in place between launches."""
    m, d = self.model, self.data
    if m.ngeom:
      wp.launch(
        _mask_geometry,
        dim=(d.nworld, m.ngeom),
        inputs=[d._world_active, self._enabled, self._count],
        outputs=[m.simpool_geom_enabled, self._masked_count],
      )
    forward.step(m, d)


@wp.struct
class _State:
  """Views of integration state. The supported models have no plugins or history."""

  time: wp.array[float]
  qpos: wp.array2d[float]
  qvel: wp.array2d[float]
  act: wp.array2d[float]
  qacc_warmstart: wp.array2d[float]
  ctrl: wp.array2d[float]
  qfrc_applied: wp.array2d[float]
  xfrc_applied: wp.array2d[wp.spatial_vector]
  eq_active: wp.array2d[bool]
  mocap_pos: wp.array2d[wp.vec3]
  mocap_quat: wp.array2d[wp.quat]
  userdata: wp.array2d[float]


def _view(d):
  state = _State()
  state.time = d.time
  state.qpos = d.qpos
  state.qvel = d.qvel
  state.act = d.act
  state.qacc_warmstart = d.qacc_warmstart
  state.ctrl = d.ctrl
  state.qfrc_applied = d.qfrc_applied
  state.xfrc_applied = d.xfrc_applied
  state.eq_active = d.eq_active
  state.mocap_pos = d.mocap_pos
  state.mocap_quat = d.mocap_quat
  state.userdata = d.userdata
  return state


@wp.kernel
def _copy_state(rows: wp.array[int], scatter: bool, src: _State, dst: _State):
  # Copy only selected worlds. No pack/unpack pass over the parked rows.
  row, col = wp.tid()
  a = wp.where(scatter, row, rows[row])
  b = wp.where(scatter, rows[row], row)
  if col == 0:
    dst.time[b] = src.time[a]
  if col < src.qpos.shape[1]:
    dst.qpos[b, col] = src.qpos[a, col]
  if col < src.qvel.shape[1]:
    dst.qvel[b, col] = src.qvel[a, col]
  if col < src.act.shape[1]:
    dst.act[b, col] = src.act[a, col]
  if col < src.qacc_warmstart.shape[1]:
    dst.qacc_warmstart[b, col] = src.qacc_warmstart[a, col]
  if col < src.ctrl.shape[1]:
    dst.ctrl[b, col] = src.ctrl[a, col]
  if col < src.qfrc_applied.shape[1]:
    dst.qfrc_applied[b, col] = src.qfrc_applied[a, col]
  if col < src.xfrc_applied.shape[1]:
    dst.xfrc_applied[b, col] = src.xfrc_applied[a, col]
  if col < src.eq_active.shape[1]:
    dst.eq_active[b, col] = src.eq_active[a, col]
  if col < src.mocap_pos.shape[1]:
    dst.mocap_pos[b, col] = src.mocap_pos[a, col]
  if col < src.mocap_quat.shape[1]:
    dst.mocap_quat[b, col] = src.mocap_quat[a, col]
  if col < src.userdata.shape[1]:
    dst.userdata[b, col] = src.userdata[a, col]


@wp.kernel
def _gather_geometry(rows: wp.array[int], src: wp.array2d[wp.uint8], dest: wp.array2d[wp.uint8]):
  row, col = wp.tid()
  dest[row, col] = src[rows[row], col]


def _indices(rows, width, count=None):
  rows = tuple(rows)
  if any(isinstance(r, (bool, np.bool_)) for r in rows):
    raise ValueError("expected integer world indices, not a boolean mask")
  ids = tuple(operator.index(r) for r in rows)
  if not ids or len(ids) != len(set(ids)) or min(ids) < 0 or max(ids) >= width:
    raise ValueError("expected nonempty distinct world indices inside the source batch")
  if count is not None and len(ids) != count:
    raise ValueError("changing compact width requires a new workspace")
  return np.asarray(ids, dtype=np.int32)


class CompactStep:
  """Gather selected worlds, run a smaller physics batch and scatter integration state.

  Use one workspace per active width. Supply a single host model shared by all worlds. Row
  variation may come from integration state and geometry enablement. Other per-row model
  overrides are unsupported. The contact budget of the source batch is retained.
  """

  def __init__(self, mjm: mujoco.MjModel, d: types.Data, rows, *, geom_enabled=None):
    """Allocate scratch for the specified indices and bind the source data."""
    if mjm.nplugin:
      raise ValueError("world compaction does not support plugins")
    ids = _indices(rows, d.nworld)
    self._source = d
    self._enabled = geom_enabled
    self._rows = wp.array(ids, dtype=int, device=d.qpos.device)
    self.model = io.put_model(mjm)
    _validate(self.model, d)
    self.data = io.make_data(
      mjm, nworld=len(ids), naconmax=d.naconmax, naccdmax=d.naccdmax, njmax=d.njmax, njmax_nnz=d.njmax_nnz
    )
    if geom_enabled is not None:
      self.model.simpool_geom_enabled = geom_enabled
      collision_driver._validate_simpool_masks(self.model, d.nworld)
      self.model.simpool_geom_enabled = wp.empty((len(ids), mjm.ngeom), dtype=wp.uint8, device=d.qpos.device)
    self._full, self._compact = _view(d), _view(self.data)
    # Check every copied extent before launching an indexed device kernel.
    for name in _State.cls.__annotations__:
      full, small = getattr(self._full, name), getattr(self._compact, name)
      if full.shape != (d.nworld, *small.shape[1:]) or full.device != small.device:
        raise ValueError(f"incompatible state field: {name}")
    self._dim = (len(ids), max(mjm.nq, mjm.nv, mjm.na, mjm.nu, mjm.nbody, mjm.neq, mjm.nmocap, mjm.nuserdata))

  def select(self, rows):
    """Change indices at fixed width without reallocating or recapturing a graph."""
    self._rows.assign(_indices(rows, self._source.nworld, self.data.nworld))

  def step(self, steps: int = 1):
    """Advance a fixed selection for a positive number of steps, including gather and scatter."""
    if isinstance(steps, (bool, np.bool_)):
      raise ValueError("steps must be an integer count")
    steps = operator.index(steps)
    if steps <= 0:
      raise ValueError("steps must be positive")
    m, d = self.model, self.data
    if self._enabled is not None:
      wp.launch(_gather_geometry, dim=(d.nworld, m.ngeom), inputs=[self._rows, self._enabled], outputs=[m.simpool_geom_enabled])
    wp.launch(_copy_state, dim=self._dim, inputs=[self._rows, False, self._full], outputs=[self._compact])
    for _ in range(steps):
      forward.step(m, d)
    wp.launch(_copy_state, dim=self._dim, inputs=[self._rows, True, self._compact], outputs=[self._full])
