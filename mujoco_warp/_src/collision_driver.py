# Copyright 2025 The Newton Developers
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

from typing import Any, Optional

import warp as wp

from mujoco_warp._src.collision_convex import convex_narrowphase
from mujoco_warp._src.collision_core import CollisionContext
from mujoco_warp._src.collision_core import create_collision_context
from mujoco_warp._src.collision_core import sap_binary_search
from mujoco_warp._src.collision_core import sap_range
from mujoco_warp._src.collision_flex import flex_collision
from mujoco_warp._src.collision_primitive import primitive_narrowphase
from mujoco_warp._src.collision_sdf import sdf_narrowphase
from mujoco_warp._src.math import upper_tri_index
from mujoco_warp._src.types import MJ_MAXVAL
from mujoco_warp._src.types import BroadphaseFilter
from mujoco_warp._src.types import BroadphaseType
from mujoco_warp._src.types import CollisionType
from mujoco_warp._src.types import Data
from mujoco_warp._src.types import DisableBit
from mujoco_warp._src.types import EnableBit
from mujoco_warp._src.types import GeomType
from mujoco_warp._src.types import Model
from mujoco_warp._src.types import SleepState
from mujoco_warp._src.types import mat23
from mujoco_warp._src.types import mat63
from mujoco_warp._src.warp_util import cache_kernel
from mujoco_warp._src.warp_util import event_scope

wp.set_module_options({"enable_backward": False, "default_grid_stride": False})

# Corresponding table to MuJoCo's mjCOLLISIONFUNC table in engine_collision_driver.c
MJ_COLLISION_TABLE = {
  (GeomType.PLANE, GeomType.SPHERE): CollisionType.PRIMITIVE,
  (GeomType.PLANE, GeomType.CAPSULE): CollisionType.PRIMITIVE,
  (GeomType.PLANE, GeomType.ELLIPSOID): CollisionType.PRIMITIVE,
  (GeomType.PLANE, GeomType.CYLINDER): CollisionType.PRIMITIVE,
  (GeomType.PLANE, GeomType.BOX): CollisionType.PRIMITIVE,
  (GeomType.PLANE, GeomType.MESH): CollisionType.PRIMITIVE,
  (GeomType.HFIELD, GeomType.SPHERE): CollisionType.CONVEX,
  (GeomType.HFIELD, GeomType.CAPSULE): CollisionType.CONVEX,
  (GeomType.HFIELD, GeomType.ELLIPSOID): CollisionType.CONVEX,
  (GeomType.HFIELD, GeomType.CYLINDER): CollisionType.CONVEX,
  (GeomType.HFIELD, GeomType.BOX): CollisionType.CONVEX,
  (GeomType.HFIELD, GeomType.MESH): CollisionType.CONVEX,
  (GeomType.SPHERE, GeomType.SPHERE): CollisionType.PRIMITIVE,
  (GeomType.SPHERE, GeomType.CAPSULE): CollisionType.PRIMITIVE,
  (GeomType.SPHERE, GeomType.ELLIPSOID): CollisionType.CONVEX,
  (GeomType.SPHERE, GeomType.CYLINDER): CollisionType.PRIMITIVE,
  (GeomType.SPHERE, GeomType.BOX): CollisionType.PRIMITIVE,
  (GeomType.SPHERE, GeomType.MESH): CollisionType.CONVEX,
  (GeomType.CAPSULE, GeomType.CAPSULE): CollisionType.PRIMITIVE,
  (GeomType.CAPSULE, GeomType.ELLIPSOID): CollisionType.CONVEX,
  (GeomType.CAPSULE, GeomType.CYLINDER): CollisionType.CONVEX,
  (GeomType.CAPSULE, GeomType.BOX): CollisionType.PRIMITIVE,
  (GeomType.CAPSULE, GeomType.MESH): CollisionType.CONVEX,
  (GeomType.ELLIPSOID, GeomType.ELLIPSOID): CollisionType.CONVEX,
  (GeomType.ELLIPSOID, GeomType.CYLINDER): CollisionType.CONVEX,
  (GeomType.ELLIPSOID, GeomType.BOX): CollisionType.CONVEX,
  (GeomType.ELLIPSOID, GeomType.MESH): CollisionType.CONVEX,
  (GeomType.CYLINDER, GeomType.CYLINDER): CollisionType.CONVEX,
  (GeomType.CYLINDER, GeomType.BOX): CollisionType.CONVEX,
  (GeomType.CYLINDER, GeomType.MESH): CollisionType.CONVEX,
  (GeomType.BOX, GeomType.BOX): CollisionType.CONVEX,  # overwritten by NATIVECCD disable flag
  (GeomType.BOX, GeomType.MESH): CollisionType.CONVEX,
  (GeomType.MESH, GeomType.MESH): CollisionType.CONVEX,
}


# TODO(team): Implement narrowphase flex collision support for:
#             - HFIELD
#             - SDF
MJ_FLEX_COLLISION_TABLE = {
  (GeomType.PLANE, GeomType.FLEX): CollisionType.PRIMITIVE,
  (GeomType.SPHERE, GeomType.FLEX): CollisionType.PRIMITIVE,
  (GeomType.CAPSULE, GeomType.FLEX): CollisionType.PRIMITIVE,
  (GeomType.BOX, GeomType.FLEX): CollisionType.PRIMITIVE,
  (GeomType.CYLINDER, GeomType.FLEX): CollisionType.PRIMITIVE,
  (GeomType.MESH, GeomType.FLEX): CollisionType.CONVEX,
  (GeomType.ELLIPSOID, GeomType.FLEX): CollisionType.CONVEX,
}


@wp.func
def _plane_filter(
  size1: float, size2: float, margin1: float, margin2: float, xpos1: wp.vec3, xpos2: wp.vec3, xmat1: wp.mat33, xmat2: wp.mat33
) -> bool:
  if size1 == 0.0:
    # geom1 is a plane
    dist = wp.dot(xpos2 - xpos1, wp.vec3(xmat1[0, 2], xmat1[1, 2], xmat1[2, 2]))
    return dist <= size2 + margin1 + margin2
  elif size2 == 0.0:
    # geom2 is a plane
    dist = wp.dot(xpos1 - xpos2, wp.vec3(xmat2[0, 2], xmat2[1, 2], xmat2[2, 2]))
    return dist <= size1 + margin1 + margin2

  return True


@wp.func
def _sphere_filter(size1: float, size2: float, margin1: float, margin2: float, xpos1: wp.vec3, xpos2: wp.vec3) -> bool:
  bound = size1 + size2 + margin1 + margin2
  dif = xpos2 - xpos1
  dist_sq = wp.dot(dif, dif)
  return dist_sq <= bound * bound


# TODO(team): improve performance by precomputing bounding box
@wp.func
def _aabb_filter(
  # In:
  center1: wp.vec3,
  center2: wp.vec3,
  size1: wp.vec3,
  size2: wp.vec3,
  margin1: float,
  margin2: float,
  xpos1: wp.vec3,
  xpos2: wp.vec3,
  xmat1: wp.mat33,
  xmat2: wp.mat33,
) -> bool:
  """Axis aligned boxes collision.

  references: see Ericson, Real-time Collision Detection section 4.2.
              filterBox: filter contact based on global AABBs.
  """
  center1 = xmat1 @ center1 + xpos1
  center2 = xmat2 @ center2 + xpos2

  margin = margin1 + margin2

  max_x1 = -MJ_MAXVAL
  max_y1 = -MJ_MAXVAL
  max_z1 = -MJ_MAXVAL
  min_x1 = MJ_MAXVAL
  min_y1 = MJ_MAXVAL
  min_z1 = MJ_MAXVAL

  max_x2 = -MJ_MAXVAL
  max_y2 = -MJ_MAXVAL
  max_z2 = -MJ_MAXVAL
  min_x2 = MJ_MAXVAL
  min_y2 = MJ_MAXVAL
  min_z2 = MJ_MAXVAL

  sign = wp.vec2(-1.0, 1.0)

  for i in range(2):
    for j in range(2):
      for k in range(2):
        corner1 = wp.vec3(sign[i] * size1[0], sign[j] * size1[1], sign[k] * size1[2])
        pos1 = xmat1 @ corner1

        corner2 = wp.vec3(sign[i] * size2[0], sign[j] * size2[1], sign[k] * size2[2])
        pos2 = xmat2 @ corner2

        if pos1[0] > max_x1:
          max_x1 = pos1[0]

        if pos1[1] > max_y1:
          max_y1 = pos1[1]

        if pos1[2] > max_z1:
          max_z1 = pos1[2]

        if pos1[0] < min_x1:
          min_x1 = pos1[0]

        if pos1[1] < min_y1:
          min_y1 = pos1[1]

        if pos1[2] < min_z1:
          min_z1 = pos1[2]

        if pos2[0] > max_x2:
          max_x2 = pos2[0]

        if pos2[1] > max_y2:
          max_y2 = pos2[1]

        if pos2[2] > max_z2:
          max_z2 = pos2[2]

        if pos2[0] < min_x2:
          min_x2 = pos2[0]

        if pos2[1] < min_y2:
          min_y2 = pos2[1]

        if pos2[2] < min_z2:
          min_z2 = pos2[2]

  if center1[0] + max_x1 + margin < center2[0] + min_x2:
    return False
  if center1[1] + max_y1 + margin < center2[1] + min_y2:
    return False
  if center1[2] + max_z1 + margin < center2[2] + min_z2:
    return False
  if center2[0] + max_x2 + margin < center1[0] + min_x1:
    return False
  if center2[1] + max_y2 + margin < center1[1] + min_y1:
    return False
  if center2[2] + max_z2 + margin < center1[2] + min_z1:
    return False

  return True


# TODO(team): improve performance by precomputing bounding box
@wp.func
def _obb_filter(
  # In:
  center1: wp.vec3,
  center2: wp.vec3,
  size1: wp.vec3,
  size2: wp.vec3,
  margin1: float,
  margin2: float,
  xpos1: wp.vec3,
  xpos2: wp.vec3,
  xmat1: wp.mat33,
  xmat2: wp.mat33,
) -> bool:
  """Oriented bounding boxes collision (see Gottschalk et al.), see mj_collideOBB."""
  margin = margin1 + margin2

  xcenter = mat23()
  normal = mat63()
  proj = wp.vec2()
  radius = wp.vec2()

  # compute centers in local coordinates
  xcenter[0] = xmat1 @ center1 + xpos1
  xcenter[1] = xmat2 @ center2 + xpos2

  # compute normals in global coordinates
  normal[0] = wp.vec3(xmat1[0, 0], xmat1[1, 0], xmat1[2, 0])
  normal[1] = wp.vec3(xmat1[0, 1], xmat1[1, 1], xmat1[2, 1])
  normal[2] = wp.vec3(xmat1[0, 2], xmat1[1, 2], xmat1[2, 2])
  normal[3] = wp.vec3(xmat2[0, 0], xmat2[1, 0], xmat2[2, 0])
  normal[4] = wp.vec3(xmat2[0, 1], xmat2[1, 1], xmat2[2, 1])
  normal[5] = wp.vec3(xmat2[0, 2], xmat2[1, 2], xmat2[2, 2])

  # check intersections
  for j in range(2):
    for k in range(3):
      for i in range(2):
        proj[i] = wp.dot(xcenter[i], normal[3 * j + k])
        if i == 0:
          size = size1
        else:
          size = size2

        # fmt: off
        radius[i] = (
            wp.abs(size[0] * wp.dot(normal[3 * i + 0], normal[3 * j + k]))
          + wp.abs(size[1] * wp.dot(normal[3 * i + 1], normal[3 * j + k]))
          + wp.abs(size[2] * wp.dot(normal[3 * i + 2], normal[3 * j + k]))
        )
        # fmt: on
      if radius[0] + radius[1] + margin < wp.abs(proj[1] - proj[0]):
        return False

  return True


def _broadphase_filter(opt_broadphase_filter: int, ngeom_aabb: int, ngeom_rbound: int, ngeom_margin: int, ngeom_gap: int):
  @wp.func
  def func(
    # Model:
    geom_aabb: wp.array3d[wp.vec3],
    geom_rbound: wp.array2d[float],
    geom_margin: wp.array2d[float],
    geom_gap: wp.array2d[float],
    # Data in:
    geom_xpos_in: wp.array2d[wp.vec3],
    geom_xmat_in: wp.array2d[wp.mat33],
    # In:
    geom1: int,
    geom2: int,
    worldid: int,
  ) -> bool:
    # 1: plane
    # 2: sphere
    # 4: aabb
    # 8: obb

    aabb_id = worldid % ngeom_aabb if wp.static(ngeom_aabb > 1) else 0
    center1, center2 = geom_aabb[aabb_id, geom1, 0], geom_aabb[aabb_id, geom2, 0]  # kernel_analyzer: ignore
    size1, size2 = geom_aabb[aabb_id, geom1, 1], geom_aabb[aabb_id, geom2, 1]  # kernel_analyzer: ignore

    rbound_id = worldid % ngeom_rbound if wp.static(ngeom_rbound > 1) else 0
    rbound1, rbound2 = geom_rbound[rbound_id, geom1], geom_rbound[rbound_id, geom2]  # kernel_analyzer: ignore
    margin_id = worldid % ngeom_margin if wp.static(ngeom_margin > 1) else 0
    margin1, margin2 = geom_margin[margin_id, geom1], geom_margin[margin_id, geom2]  # kernel_analyzer: ignore
    gap_id = worldid % ngeom_gap if wp.static(ngeom_gap > 1) else 0
    gap1, gap2 = geom_gap[gap_id, geom1], geom_gap[gap_id, geom2]  # kernel_analyzer: ignore
    effective_margin1 = margin1 + gap1
    effective_margin2 = margin2 + gap2
    xpos1, xpos2 = geom_xpos_in[worldid, geom1], geom_xpos_in[worldid, geom2]
    xmat1, xmat2 = geom_xmat_in[worldid, geom1], geom_xmat_in[worldid, geom2]

    if rbound1 == 0.0 or rbound2 == 0.0:
      if wp.static(opt_broadphase_filter & BroadphaseFilter.PLANE):
        return _plane_filter(rbound1, rbound2, effective_margin1, effective_margin2, xpos1, xpos2, xmat1, xmat2)
    else:
      if wp.static(opt_broadphase_filter & BroadphaseFilter.SPHERE):
        if not _sphere_filter(rbound1, rbound2, effective_margin1, effective_margin2, xpos1, xpos2):
          return False
      if wp.static(opt_broadphase_filter & BroadphaseFilter.AABB):
        if not _aabb_filter(center1, center2, size1, size2, effective_margin1, effective_margin2, xpos1, xpos2, xmat1, xmat2):
          return False
      if wp.static(opt_broadphase_filter & BroadphaseFilter.OBB):
        if not _obb_filter(center1, center2, size1, size2, effective_margin1, effective_margin2, xpos1, xpos2, xmat1, xmat2):
          return False

    return True

  return func


@wp.func
def _add_geom_pair(
  # Model:
  geom_type: wp.array[int],
  nxn_pairid: wp.array[wp.vec2i],
  # Data in:
  naconmax_in: int,
  # In:
  geom1: int,
  geom2: int,
  worldid: int,
  nxnid: int,
  # Data out:
  ncollision_out: wp.array[int],
  # Out:
  collision_pair_out: wp.array[wp.vec2i],
  collision_pairid_out: wp.array[wp.vec2i],
  collision_worldid_out: wp.array[int],
):
  pairid = wp.atomic_add(ncollision_out, 0, 1)

  if pairid >= naconmax_in:
    return

  type1 = geom_type[geom1]
  type2 = geom_type[geom2]

  if type1 > type2:
    pair = wp.vec2i(geom2, geom1)
  else:
    pair = wp.vec2i(geom1, geom2)

  collision_pair_out[pairid] = pair
  collision_pairid_out[pairid] = nxn_pairid[nxnid]
  collision_worldid_out[pairid] = worldid


SIMPOOL_GEOM_MASK_VERSION = 2
_SAP_SENTINEL = 3.4028234663852886e+38


def _validate_simpool_masks(
  m: Model,
  nworld: int,
) -> tuple[Optional[wp.array], Optional[wp.array], Optional[wp.array], int]:
  geom_enabled = getattr(m, "simpool_geom_enabled", None)
  active_geom_id = getattr(m, "simpool_active_geom_id", None)
  enabled_count = getattr(m, "simpool_enabled_count", None)
  if (active_geom_id is None) != (enabled_count is None):
    raise ValueError("simpool_active_geom_id and simpool_enabled_count must be set together")
  if active_geom_id is not None and geom_enabled is None:
    raise ValueError("simpool_geom_enabled is required when compact SAP metadata is set")
  device = m.geom_pos.device
  if geom_enabled is not None:
    if (
      geom_enabled.ndim != 2
      or geom_enabled.shape != (nworld, m.ngeom)
      or geom_enabled.dtype != wp.uint8
      or not geom_enabled.is_contiguous
      or geom_enabled.device != device
    ):
      raise ValueError("invalid simpool_geom_enabled array")
  if active_geom_id is not None:
    if (
      active_geom_id.ndim != 2
      or active_geom_id.shape[0] != nworld
      or not 1 <= active_geom_id.shape[1] <= m.ngeom
      or active_geom_id.dtype != wp.int32
      or not active_geom_id.is_contiguous
      or active_geom_id.device != device
    ):
      raise ValueError("invalid simpool_active_geom_id array")
    if (
      enabled_count.ndim != 1
      or enabled_count.shape != (nworld,)
      or enabled_count.dtype != wp.int32
      or not enabled_count.is_contiguous
      or enabled_count.device != device
    ):
      raise ValueError("invalid simpool_enabled_count array")
    return geom_enabled, active_geom_id, enabled_count, int(active_geom_id.shape[1])
  return geom_enabled, None, None, int(m.ngeom)


@cache_kernel
def _sap_project(opt_broadphase: int, compact: bool = False):
  @wp.kernel(module="unique", enable_backward=False, grid_stride=False)
  def sap_project(
    # Model:
    ngeom: int,
    width: int,
    geom_rbound: wp.array2d[float],
    geom_margin: wp.array2d[float],
    geom_gap: wp.array2d[float],
    # Data in:
    geom_xpos_in: wp.array2d[wp.vec3],
    nworld_in: int,
    # In:
    direction_in: wp.vec3,
    active_geom_id_in: wp.array2d[int],
    enabled_count_in: wp.array[int],
    # Out:
    projection_lower_out: wp.array2d[float],
    projection_upper_out: wp.array2d[float],
    sort_index_out: wp.array2d[int],
    segment_start_out: wp.array[int],
    segment_end_out: wp.array[int],
  ):
    worldid, slotid = wp.tid()

    if wp.static(compact):
      count = wp.min(wp.max(enabled_count_in[worldid], 0), width)
      if wp.static(opt_broadphase == BroadphaseType.SAP_SEGMENTED):
        if slotid == 0:
          base = worldid * width
          segment_start_out[worldid] = base
          segment_end_out[worldid] = base + count
      sort_index_out[worldid, slotid] = slotid
      if slotid >= count:
        projection_lower_out[worldid, slotid] = _SAP_SENTINEL
        projection_upper_out[worldid, slotid] = _SAP_SENTINEL
        return
      geomid = active_geom_id_in[worldid, slotid]
      if geomid < 0 or geomid >= ngeom:
        projection_lower_out[worldid, slotid] = MJ_MAXVAL
        projection_upper_out[worldid, slotid] = MJ_MAXVAL
        return
      xpos = geom_xpos_in[worldid, geomid]
      rbound = geom_rbound[worldid % geom_rbound.shape[0], geomid]
      if rbound == 0.0:
        # geom is a plane
        rbound = MJ_MAXVAL
      radius = rbound + geom_margin[worldid % geom_margin.shape[0], geomid] + geom_gap[worldid % geom_gap.shape[0], geomid]
      center = wp.dot(direction_in, xpos)
      lower = center - radius
      upper = center + radius
      if wp.isfinite(lower) and wp.isfinite(upper) and lower < _SAP_SENTINEL:
        projection_lower_out[worldid, slotid] = lower
        projection_upper_out[worldid, slotid] = upper
      else:
        projection_lower_out[worldid, slotid] = MJ_MAXVAL
        projection_upper_out[worldid, slotid] = MJ_MAXVAL
    else:
      geomid = slotid
      xpos = geom_xpos_in[worldid, geomid]
      rbound = geom_rbound[worldid % geom_rbound.shape[0], geomid]

      if rbound == 0.0:
        # geom is a plane
        rbound = MJ_MAXVAL

      radius = rbound + geom_margin[worldid % geom_margin.shape[0], geomid] + geom_gap[worldid % geom_gap.shape[0], geomid]
      center = wp.dot(direction_in, xpos)

      sort_index_out[worldid, geomid] = geomid
      if not wp.isnan(center):
        projection_lower_out[worldid, geomid] = center - radius
        projection_upper_out[worldid, geomid] = center + radius
      else:
        projection_lower_out[worldid, geomid] = MJ_MAXVAL
        projection_upper_out[worldid, geomid] = MJ_MAXVAL

      if wp.static(opt_broadphase == BroadphaseType.SAP_SEGMENTED):
        if geomid == 0:
          segment_start_out[worldid] = worldid * ngeom
          if worldid == nworld_in - 1:
            segment_start_out[nworld_in] = nworld_in * ngeom

  return sap_project


@wp.kernel(enable_backward=False)
def _sap_range_compact(
  width: int,
  enabled_count_in: wp.array[int],
  lower_in: wp.array2d[float],
  upper_in: wp.array2d[float],
  sort_index_in: wp.array2d[int],
  range_out: wp.array2d[int],
):
  worldid, sortedid = wp.tid()
  count = wp.min(wp.max(enabled_count_in[worldid], 0), width)
  if count <= 1 or sortedid >= count - 1:
    range_out[worldid, sortedid] = 0
    return
  idx = sort_index_in[worldid, sortedid]
  upper = upper_in[worldid, idx]
  limit = _sap_binary_search(lower_in[worldid], upper, sortedid + 1, count)
  limit = wp.min(count - 1, limit)
  range_out[worldid, sortedid] = limit - sortedid


_INT32_MAX = (1 << 31) - 1


@wp.func
def _sap_binary_search(values: wp.array[Any], value: Any, lower: int, upper: int) -> int:
  """Overflow-safe binary search for the first element > value in sorted array."""
  while lower < upper:
    mid = lower + ((upper - lower) >> 1)
    if values[mid] > value:
      upper = mid
    else:
      lower = mid + 1
  return upper


@wp.func
def _sap_upper_tri_index(n: int, i: int, j: int) -> int:
  """Overflow-safe upper-triangular pair index (excluding diagonal)."""
  n64 = wp.int64(n)
  i64 = wp.int64(i)
  j64 = wp.int64(j)
  return wp.int32(((i64 * (wp.int64(2) * n64 - i64 - wp.int64(3))) >> wp.int64(1)) + j64 - wp.int64(1))


def _sap_deterministic_spec(width: int) -> tuple[int, int, int]:
  mode = int(wp.config.deterministic)
  bound = max(1, (width + 8) // 10)
  det_bound = bound if mode != int(wp.DeterministicMode.NOT_GUARANTEED) else 0
  return mode, bound, det_bound


def _check_sap_int32_bounds(nworld: int, width: int, deterministic_bound: int, ngeom: int = 0) -> None:
  if ngeom > 0 and ngeom * (ngeom - 1) // 2 > _INT32_MAX:
    raise ValueError(f"SAP physical pair table exceeds int32 range: ngeom={ngeom}")
  if nworld <= 0 or width <= 0:
    return
  nsweep = 5 * width
  if nworld * width > _INT32_MAX or nsweep > _INT32_MAX:
    raise ValueError(f"SAP launch dimensions exceed int32 range: nworld={nworld}, width={width}")
  if nworld * (width * (width - 1) // 2) > _INT32_MAX:
    raise ValueError(f"SAP flattened scan count exceeds int32 range: nworld={nworld}, width={width}")
  if deterministic_bound > 0 and nworld * nsweep * deterministic_bound > _INT32_MAX:
    raise ValueError(
      f"SAP deterministic record buffer exceeds int32 range: nworld={nworld}, width={width}, bound={deterministic_bound}"
    )


@cache_kernel
def _sap_broadphase(
  opt_broadphase_filter: int,
  ngeom_aabb: int,
  ngeom_rbound: int,
  ngeom_margin: int,
  ngeom_gap: int,
  enable_sleep: bool = False,
  incremental: bool = False,
  masked: bool = False,
  compact: bool = False,
  deterministic_mode: int = 0,
  deterministic_bound: int = 0,
):
  mode = wp.DeterministicMode(deterministic_mode)
  module_options = {"deterministic": mode}
  if deterministic_bound > 0 and mode != wp.DeterministicMode.NOT_GUARANTEED:
    module_options["deterministic_max_records"] = deterministic_bound

  @wp.kernel(module="unique", enable_backward=False, grid_stride=False, module_options=module_options)
  def kernel(
    # Model:
    ngeom: int,
    width: int,
    geom_type: wp.array[int],
    geom_bodyid: wp.array[int],
    geom_aabb: wp.array3d[wp.vec3],
    geom_rbound: wp.array2d[float],
    geom_margin: wp.array2d[float],
    geom_gap: wp.array2d[float],
    geom_enabled: wp.array2d[wp.uint8],
    active_geom_id_in: wp.array2d[int],
    nxn_pairid: wp.array[wp.vec2i],
    # Data in:
    geom_xpos_in: wp.array2d[wp.vec3],
    geom_xmat_in: wp.array2d[wp.mat33],
    body_awake_in: wp.array2d[int],
    nworld_in: int,
    naconmax_in: int,
    # In:
    sort_index_in: wp.array2d[int],
    cumulative_sum_in: wp.array[int],
    nsweep_in: int,
    body_awake_prev_in: wp.array2d[int],
    # Data out:
    ncollision_out: wp.array[int],
    # Out:
    collision_pair_out: wp.array[wp.vec2i],
    collision_pairid_out: wp.array[wp.vec2i],
    collision_worldid_out: wp.array[int],
  ):
    worldid, localid = wp.tid()

    base = worldid * width
    world_start = 0
    if base > 0:
      world_start = cumulative_sum_in[base - 1]
    world_end = cumulative_sum_in[base + width - 1]
    world_count = world_end - world_start
    if localid >= world_count:
      return
    offset = localid

    while offset < world_count:
      worldgeomid = world_start + offset
      if world_count - offset <= nsweep_in:
        offset = world_count
      else:
        offset += nsweep_in

      # binary search to find current and next geom pair indices
      i = _sap_binary_search(cumulative_sum_in, worldgeomid, base, base + width)
      prev_sum = 0
      if i > 0:
        prev_sum = cumulative_sum_in[i - 1]
      j = i + (worldgeomid - prev_sum) + 1

      i -= base
      j -= base

      # get geom indices (compact slot indices translate to physical geom IDs)
      s1 = sort_index_in[worldid, i]
      s2 = sort_index_in[worldid, j]
      if wp.static(compact):
        geom1 = active_geom_id_in[worldid, s1]
        geom2 = active_geom_id_in[worldid, s2]
        if geom1 < 0 or geom1 >= ngeom or geom2 < 0 or geom2 >= ngeom or geom1 == geom2:
          continue
      else:
        geom1 = s1
        geom2 = s2

      # find linear index of (geom1, geom2) in upper triangular nxn_pairid
      if geom2 < geom1:
        idx = _sap_upper_tri_index(ngeom, geom2, geom1)
      else:
        idx = _sap_upper_tri_index(ngeom, geom1, geom2)
      pairid = nxn_pairid[idx]
      if pairid[0] < -1 and pairid[1] < 0:
        continue
      if wp.static(masked):
        if geom_enabled[worldid, geom1] == 0 or geom_enabled[worldid, geom2] == 0:
          continue

      if wp.static(enable_sleep):
        b1 = geom_bodyid[geom1]
        b2 = geom_bodyid[geom2]
        s1 = body_awake_in[worldid, b1]
        s2 = body_awake_in[worldid, b2]
        if s1 == SleepState.ASLEEP and s2 == SleepState.ASLEEP:
          continue
        if (s1 == SleepState.ASLEEP and s2 == SleepState.STATIC) or (s2 == SleepState.ASLEEP and s1 == SleepState.STATIC):
          continue

        if wp.static(incremental):
          # only re-emit pairs that pass 1 skipped (see _nxn_broadphase for rationale)
          p1 = body_awake_prev_in[worldid, b1]
          p2 = body_awake_prev_in[worldid, b2]
          skipped_pass1 = (
            (p1 == SleepState.ASLEEP and p2 == SleepState.ASLEEP)
            or (p1 == SleepState.ASLEEP and p2 == SleepState.STATIC)
            or (p2 == SleepState.ASLEEP and p1 == SleepState.STATIC)
          )
          if not skipped_pass1:
            continue

      if (
        wp.static(_broadphase_filter(opt_broadphase_filter, ngeom_aabb, ngeom_rbound, ngeom_margin, ngeom_gap))(
          geom_aabb, geom_rbound, geom_margin, geom_gap, geom_xpos_in, geom_xmat_in, geom1, geom2, worldid
        )
        or pairid[1] >= 0
      ):
        _add_geom_pair(
          geom_type,
          nxn_pairid,
          naconmax_in,
          geom1,
          geom2,
          worldid,
          idx,
          ncollision_out,
          collision_pair_out,
          collision_pairid_out,
          collision_worldid_out,
        )

  return kernel


@cache_kernel
def _segmented_sort(tile_size: int):
  @wp.kernel(module="unique", grid_stride=False)
  def segmented_sort(
    # In:
    projection_lower_in: wp.array2d[float],
    sort_index_in: wp.array2d[int],
    # Out:
    projection_lower_out: wp.array2d[float],
    sort_index_out: wp.array2d[int],
  ):
    worldid = wp.tid()

    # Load input into shared memory
    keys = wp.tile_load(projection_lower_in[worldid], shape=tile_size, storage="shared")
    values = wp.tile_load(sort_index_in[worldid], shape=tile_size, storage="shared")

    # Perform in-place sorting
    wp.tile_sort(keys, values)

    # Store sorted shared memory into output arrays
    wp.tile_store(projection_lower_out[worldid], keys)
    wp.tile_store(sort_index_out[worldid], values)

  return segmented_sort


@event_scope
def sap_broadphase(
  m: Model,
  d: Data,
  ctx: CollisionContext,
  awake_prev: Optional[wp.array] = None,
):
  """Runs broadphase collision detection using a sweep-and-prune (SAP) algorithm.

  This method is more efficient than the N-squared approach for large numbers of
  objects. It works by projecting the bounding spheres of all geoms onto a
  single axis and sorting them. It then sweeps along the axis, only checking
  for overlaps between geoms whose projections are close to each other.

  For each potentially colliding pair identified by the sweep, a more precise
  bounding sphere check is performed. If this check passes, the pair is added
  to the collision arrays in `d` for the narrowphase stage.

  Two sorting strategies are supported, controlled by `m.opt.broadphase`

  - `SAP_TILE`: Uses a tile-based sort.
  - `SAP_SEGMENTED`: Uses a segmented sort.

  Unlike `nxn_broadphase`, SAP cannot be wrapped in a CUDA graph conditional to skip the
  incremental sleeping pass: its sort/scan utilities allocate scratch internally, which is
  not allowed inside a conditional body. The incremental filter in the sweep kernel still
  restricts the emitted pairs to those involving newly-awakened bodies.
  """
  geom_enabled, active_geom_id, enabled_count, width = _validate_simpool_masks(m, d.nworld)
  compact = active_geom_id is not None
  nworldwidth = d.nworld * width
  incremental = awake_prev is not None
  awake_prev_in = awake_prev if awake_prev is not None else d.body_awake
  enable_sleep = bool(m.opt.enableflags & EnableBit.SLEEP)
  det_mode, _bound, det_bound = _sap_deterministic_spec(width)
  _check_sap_int32_bounds(d.nworld, width, det_bound, ngeom=m.ngeom)

  # TODO(team): direction

  # random fixed direction
  direction = wp.vec3(0.5935, 0.7790, 0.1235)
  direction = wp.normalize(direction)

  is_segmented = m.opt.broadphase == BroadphaseType.SAP_SEGMENTED
  lower_rows = 2 * d.nworld if is_segmented else d.nworld
  projection_lower = wp.empty((lower_rows, width), dtype=float)
  projection_upper = wp.empty((d.nworld, width), dtype=float)
  sort_index = wp.empty((lower_rows, width), dtype=int)
  range_ = wp.empty((d.nworld, width), dtype=int)
  cumulative_sum = wp.empty((d.nworld, width), dtype=int)
  if is_segmented:
    if compact:
      segment_start = wp.empty(d.nworld, dtype=int)
      segment_end = wp.empty(d.nworld, dtype=int)
    else:
      segment_start = wp.empty(d.nworld + 1, dtype=int)
      segment_end = wp.empty(0, dtype=int)
  else:
    segment_start = wp.empty(0, dtype=int)
    segment_end = wp.empty(0, dtype=int)

  wp.launch(
    kernel=_sap_project(m.opt.broadphase, compact),
    dim=(d.nworld, width),
    inputs=[
      m.ngeom,
      width,
      m.geom_rbound,
      m.geom_margin,
      m.geom_gap,
      d.geom_xpos,
      d.nworld,
      direction,
      active_geom_id,
      enabled_count,
    ],
    outputs=[
      projection_lower,
      projection_upper,
      sort_index,
      segment_start,
      segment_end,
    ],
  )

  if m.opt.broadphase == BroadphaseType.SAP_TILE:
    wp.launch_tiled(
      kernel=_segmented_sort(width),
      dim=d.nworld,
      inputs=[projection_lower, sort_index],
      outputs=[projection_lower, sort_index],
      block_dim=m.block_dim.segmented_sort,
    )
  elif compact:
    wp.utils.segmented_sort_pairs(
      projection_lower, sort_index, nworldwidth, segment_start, segment_end
    )
  else:
    wp.utils.segmented_sort_pairs(
      projection_lower, sort_index, nworldwidth, segment_start
    )

  if compact:
    wp.launch(
      kernel=_sap_range_compact,
      dim=(d.nworld, width),
      inputs=[width, enabled_count, projection_lower, projection_upper, sort_index],
      outputs=[range_],
    )
  else:
    wp.launch(
      kernel=sap_range,
      dim=(d.nworld, width),
      inputs=[width, projection_lower, projection_upper, sort_index],
      outputs=[range_],
    )

  # scan is used for load balancing among the threads
  wp.utils.array_scan(range_.reshape(-1), cumulative_sum.reshape(-1), True)
  scan_out = getattr(m, "simpool_sap_cumulative_sum", None)
  if scan_out is not None:
    if (
      scan_out.ndim != 2
      or scan_out.shape != (d.nworld, width)
      or scan_out.dtype != wp.int32
      or not scan_out.is_contiguous
      or scan_out.device != cumulative_sum.device
    ):
      raise ValueError("invalid simpool_sap_cumulative_sum diagnostic array")
    wp.copy(scan_out.reshape(-1), cumulative_sum.reshape(-1))

  # Sweep each world independently so its emitted pair order does not depend
  # on d.nworld or neighbor worlds, and specialize per-thread deterministic records.
  nsweep = 5 * width
  kernel = _sap_broadphase_kernel(
    m,
    enable_sleep,
    incremental,
    geom_enabled is not None,
    compact,
    det_mode,
    det_bound,
  )
  wp.launch(
    kernel=kernel,
    dim=(d.nworld, nsweep),
    inputs=[
      m.ngeom,
      width,
      m.geom_type,
      m.geom_bodyid,
      m.geom_aabb,
      m.geom_rbound,
      m.geom_margin,
      m.geom_gap,
      geom_enabled,
      active_geom_id,
      m.nxn_pairid,
      d.geom_xpos,
      d.geom_xmat,
      d.body_awake,
      d.nworld,
      d.naconmax,
      sort_index,
      cumulative_sum.reshape(-1),
      nsweep,
      awake_prev_in,
    ],
    outputs=[d.ncollision, ctx.collision_pair, ctx.collision_pairid, ctx.collision_worldid],
  )


def _sap_broadphase_kernel(
  m: Model,
  enable_sleep: bool,
  incremental: bool,
  masked: bool,
  compact: bool,
  det_mode: int,
  det_bound: int,
):
  return _sap_broadphase(
    m.opt.broadphase_filter,
    m.geom_aabb.shape[0],
    m.geom_rbound.shape[0],
    m.geom_margin.shape[0],
    m.geom_gap.shape[0],
    enable_sleep,
    incremental,
    masked,
    compact,
    det_mode,
    det_bound,
  )


def _nxn_broadphase_kernel(
  m: Model,
  enable_sleep: bool,
  incremental: bool,
  masked: bool,
  det_mode: Optional[int] = None,
):
  if det_mode is None:
    det_mode = int(wp.config.deterministic)
  return _nxn_broadphase(
    m.opt.broadphase_filter,
    m.geom_aabb.shape[0],
    m.geom_rbound.shape[0],
    m.geom_margin.shape[0],
    m.geom_gap.shape[0],
    enable_sleep,
    incremental,
    masked,
    det_mode,
  )


def warm_simpool_sap(m: Model, nworld: Optional[int] = None) -> None:
  """Compile and load the exact broadphase kernels for this pool before graph capture."""
  if nworld is None:
    mask = getattr(m, "simpool_geom_enabled", None)
    active = getattr(m, "simpool_active_geom_id", None)
    if active is not None:
      nworld = int(active.shape[0])
    elif mask is not None:
      nworld = int(mask.shape[0])
    else:
      nworld = 1
  geom_enabled, active_geom_id, _enabled_count, width = _validate_simpool_masks(m, nworld)
  compact = active_geom_id is not None
  enable_sleep = bool(m.opt.enableflags & EnableBit.SLEEP)
  passes = (False, True) if enable_sleep else (False,)
  device = m.geom_pos.device
  with wp.ScopedDevice(device):
    if m.opt.broadphase == BroadphaseType.NXN:
      det_mode = int(wp.config.deterministic)
      for inc in passes:
        k = _nxn_broadphase_kernel(m, enable_sleep, inc, geom_enabled is not None, det_mode)
        wp.load_module(module=k.module, device=device)
      return
    det_mode, _bound, det_bound = _sap_deterministic_spec(width)
    _check_sap_int32_bounds(nworld, width, det_bound, ngeom=m.ngeom)
    wp.load_module(module=_sap_project(m.opt.broadphase, compact).module, device=device)
    if compact:
      wp.load_module(module=_sap_range_compact.module, device=device)
    else:
      wp.load_module(module=sap_range.module, device=device)
    if m.opt.broadphase == BroadphaseType.SAP_TILE:
      tmp_keys = wp.zeros((1, width), dtype=float, device=device)
      tmp_vals = wp.zeros((1, width), dtype=int, device=device)
      wp.launch_tiled(
        kernel=_segmented_sort(width),
        dim=1,
        inputs=[tmp_keys, tmp_vals],
        outputs=[tmp_keys, tmp_vals],
        block_dim=m.block_dim.segmented_sort,
        device=device,
      )
    for inc in passes:
      bp = _sap_broadphase_kernel(
        m,
        enable_sleep,
        inc,
        geom_enabled is not None,
        compact,
        det_mode,
        det_bound,
      )
      wp.load_module(module=bp.module, device=device)


@cache_kernel
def _nxn_broadphase(
  opt_broadphase_filter: int,
  ngeom_aabb: int,
  ngeom_rbound: int,
  ngeom_margin: int,
  ngeom_gap: int,
  enable_sleep: bool = False,
  incremental: bool = False,
  masked: bool = False,
  deterministic_mode: int = 0,
):
  mode = wp.DeterministicMode(deterministic_mode)
  module_options = {"deterministic": mode}
  if mode != wp.DeterministicMode.NOT_GUARANTEED:
    module_options["deterministic_max_records"] = 1

  @wp.kernel(module="unique", enable_backward=False, grid_stride=False, module_options=module_options)
  def kernel(
    # Model:
    geom_type: wp.array[int],
    geom_bodyid: wp.array[int],
    geom_aabb: wp.array3d[wp.vec3],
    geom_rbound: wp.array2d[float],
    geom_margin: wp.array2d[float],
    geom_gap: wp.array2d[float],
    geom_enabled: wp.array2d[wp.uint8],
    nxn_geom_pair: wp.array[wp.vec2i],
    nxn_pairid: wp.array[wp.vec2i],
    # Data in:
    geom_xpos_in: wp.array2d[wp.vec3],
    geom_xmat_in: wp.array2d[wp.mat33],
    body_awake_in: wp.array2d[int],
    naconmax_in: int,
    # In:
    body_awake_prev_in: wp.array2d[int],
    # Data out:
    ncollision_out: wp.array[int],
    # Out:
    collision_pair_out: wp.array[wp.vec2i],
    collision_pairid_out: wp.array[wp.vec2i],
    collision_worldid_out: wp.array[int],
  ):
    worldid, elementid = wp.tid()

    geom = nxn_geom_pair[elementid]
    geom1 = geom[0]
    geom2 = geom[1]

    if wp.static(masked):
      if geom_enabled[worldid, geom1] == 0 or geom_enabled[worldid, geom2] == 0:
        return

    if wp.static(enable_sleep):
      b1 = geom_bodyid[geom1]
      b2 = geom_bodyid[geom2]
      s1 = body_awake_in[worldid, b1]
      s2 = body_awake_in[worldid, b2]
      if s1 == SleepState.ASLEEP and s2 == SleepState.ASLEEP:
        return
      if (s1 == SleepState.ASLEEP and s2 == SleepState.STATIC) or (s2 == SleepState.ASLEEP and s1 == SleepState.STATIC):
        return

      if wp.static(incremental):
        # On the incremental pass we only want pairs that were *not* already emitted in pass 1.
        # Pass 1 skipped a pair iff both bodies were asleep, or one asleep and one static. Such a
        # pair becomes relevant now only because one of its bodies was newly awakened, so re-emit
        # it. Every other pair was handled in pass 1 and its contact geometry is unchanged.
        p1 = body_awake_prev_in[worldid, b1]
        p2 = body_awake_prev_in[worldid, b2]
        skipped_pass1 = (
          (p1 == SleepState.ASLEEP and p2 == SleepState.ASLEEP)
          or (p1 == SleepState.ASLEEP and p2 == SleepState.STATIC)
          or (p2 == SleepState.ASLEEP and p1 == SleepState.STATIC)
        )
        if not skipped_pass1:
          return

    if (
      wp.static(_broadphase_filter(opt_broadphase_filter, ngeom_aabb, ngeom_rbound, ngeom_margin, ngeom_gap))(
        geom_aabb, geom_rbound, geom_margin, geom_gap, geom_xpos_in, geom_xmat_in, geom1, geom2, worldid
      )
      or nxn_pairid[elementid][1] >= 0
    ):
      _add_geom_pair(
        geom_type,
        nxn_pairid,
        naconmax_in,
        geom1,
        geom2,
        worldid,
        elementid,
        ncollision_out,
        collision_pair_out,
        collision_pairid_out,
        collision_worldid_out,
      )

  return kernel


@wp.kernel
def _any_awake_changed(
  # Data in:
  body_awake_in: wp.array2d[int],
  # In:
  awake_prev_in: wp.array2d[int],
  # Out:
  changed_out: wp.array[int],
):
  worldid, bodyid = wp.tid()
  # benign race: every thread that fires writes the same value
  if awake_prev_in[worldid, bodyid] != body_awake_in[worldid, bodyid]:
    changed_out[0] = 1


@event_scope
def nxn_broadphase(
  m: Model,
  d: Data,
  ctx: CollisionContext,
  awake_prev: Optional[wp.array] = None,
):
  """Runs broadphase collision detection using a brute-force N-squared approach.

  This function iterates through a pre-filtered list of all possible geometry pairs and
  performs a quick bounding sphere check to identify potential collisions.

  For each pair that passes the sphere check, it populates the collision arrays in `d`
  (`d.collision_pair`, `d.collision_pairid`, etc.), which are then consumed by the
  narrowphase.

  The initial list of pairs is filtered at model creation time to exclude pairs based on
  `contype`/`conaffinity`, parent-child relationships, and explicit `<exclude>` tags.

  Passing ``awake_prev`` runs the incremental sleeping pass: only pairs involving a newly-awakened
  body are emitted. When graph conditionals are available the launch is wrapped in one gated on
  whether any body woke since pass 1 (``awake_prev != body_awake``), so the broadphase is skipped
  wholesale on steps where nothing woke; otherwise it runs unconditionally and the per-pair filter
  restricts the emitted pairs.
  """
  geom_enabled, _active_geom_id, _enabled_count, _width = _validate_simpool_masks(m, d.nworld)
  enable_sleep = bool(m.opt.enableflags & EnableBit.SLEEP)
  incremental = awake_prev is not None
  awake_prev_in = awake_prev if awake_prev is not None else d.body_awake

  # On the incremental pass, skip the broadphase wholesale via a graph conditional when nothing woke
  # since pass 1. A wake is exactly a body whose state changed between awake_prev and body_awake
  # (nothing sleeps between the passes), so the condition is derived here rather than threaded in.
  cond = None
  if incremental and m.opt.graph_conditional:
    cond = wp.zeros(1, dtype=int)
    wp.launch(_any_awake_changed, dim=(d.nworld, m.nbody), inputs=[d.body_awake, awake_prev], outputs=[cond])

  def _launch():
    wp.launch(
      _nxn_broadphase_kernel(
        m,
        enable_sleep,
        incremental,
        geom_enabled is not None,
      ),
      dim=(d.nworld, m.nxn_geom_pair_filtered.shape[0]),
      inputs=[
        m.geom_type,
        m.geom_bodyid,
        m.geom_aabb,
        m.geom_rbound,
        m.geom_margin,
        m.geom_gap,
        geom_enabled,
        m.nxn_geom_pair_filtered,
        m.nxn_pairid_filtered,
        d.geom_xpos,
        d.geom_xmat,
        d.body_awake,
        d.naconmax,
        awake_prev_in,
      ],
      outputs=[
        d.ncollision,
        ctx.collision_pair,
        ctx.collision_pairid,
        ctx.collision_worldid,
      ],
    )

  if cond is not None:
    wp.capture_if(cond, on_true=_launch)
  else:
    _launch()


def _narrowphase(m: Model, d: Data, ctx: CollisionContext):
  collision_table = MJ_COLLISION_TABLE
  if m.opt.disableflags & DisableBit.NATIVECCD:
    collision_table = collision_table.copy()
    collision_table[(GeomType.BOX, GeomType.BOX)] = CollisionType.PRIMITIVE

  convex_pairs = [key for key, value in collision_table.items() if value == CollisionType.CONVEX]
  primitive_pairs = [key for key, value in collision_table.items() if value == CollisionType.PRIMITIVE]

  # TODO(team): we should reject far-away contacts in the narrowphase instead of constraint
  #             partitioning because we can move some pressure of the atomics
  convex_narrowphase(m, d, ctx, convex_pairs)
  primitive_narrowphase(m, d, ctx, primitive_pairs)

  if m.has_sdf_geom:
    sdf_narrowphase(m, d, ctx)


@event_scope
def collision(
  m: Model,
  d: Data,
  awake_prev: Optional[wp.array] = None,
):
  """Runs the full collision detection pipeline.

  This function orchestrates the broadphase and narrowphase collision detection stages. It
  first identifies potential collision pairs using a broadphase algorithm (either N-squared
  or Sweep-and-Prune, based on `m.opt.broadphase`). Then, for each potential pair, it
  performs narrowphase collision detection to compute detailed contact information like
  distance, position, and frame.

  The results are used to populate the `d.contact` array, and the total number of contacts
  is stored in `d.nacon`.  If `d.nacon` is larger than `d.naconmax` then an overflow has
  occurred and the remaining contacts will be skipped.  If this happens, raise the `nconmax`
  parameter in `io.make_data` or `io.put_data`.

  This function will do nothing except zero out arrays if collision detection is disabled
  via `m.opt.disableflags` or if `d.nacon` is 0.

  Passing `awake_prev` (the awake state snapshotted before the post-collision wake) runs the
  incremental sleeping pass: contacts are appended to the existing buffer and only pairs involving
  a newly-awakened body are emitted.
  """
  if d.naconmax == 0 or m.opt.disableflags & (DisableBit.CONSTRAINT | DisableBit.CONTACT):
    d.nacon.zero_()
    return

  # TODO(team): create context outside collision?
  ctx = create_collision_context(d.naconmax)

  incremental = awake_prev is not None

  # The incremental sleeping pass appends newly-awakened contacts to the pass-1 buffer, so nacon is
  # preserved and only ncollision (the broadphase pair counter) is reset. nxn_broadphase also skips
  # its launch wholesale via a graph conditional when nothing woke; pre-zeroing ncollision here
  # keeps the narrowphase below a no-op in that case. SAP cannot use a conditional (its sort/scan
  # allocate internally), so it relies on the per-pair incremental filter instead.
  d.ncollision.zero_()
  if not incremental:
    d.nacon.zero_()

  if m.opt.broadphase == BroadphaseType.NXN:
    nxn_broadphase(m, d, ctx, awake_prev)
  else:
    sap_broadphase(m, d, ctx, awake_prev)

  _narrowphase(m, d, ctx)

  # Flex collision is not sleeping-aware: pass 1 emits every flex contact regardless of awake state,
  # so the incremental pass has nothing to add (and re-running it would duplicate those contacts).
  # It therefore only runs on the full pass.
  if m.nflex > 0 and not incremental:
    flex_collision(m, d, ctx)

  if m.callback.contactfilter:
    m.callback.contactfilter(m, d)
