"""State isolation and capture tests for active world selection."""

import mujoco
import numpy as np
import warp as wp
from absl.testing import absltest
from absl.testing import parameterized

import mujoco_warp as mjw
from mujoco_warp import worlds
from mujoco_warp._src import types

_XML = """
<mujoco>
  <option iterations="8" integrator="{}"/>
  <size nuserdata="2"/>
  <worldbody>
    <geom type="plane" size="1 1 1"/>
    <body pos="0 0 .09"><freejoint/><geom size=".1" mass=".2"/></body>
    <body pos=".6 0 .3"><joint name="slide" type="slide"/><geom size=".03"/></body>
  </worldbody>
  <actuator><general joint="slide" dyntype="filter" dynprm=".03"/></actuator>
</mujoco>
"""


def _batch(integrator="Euler"):
  host = mujoco.MjModel.from_xml_string(_XML.format(integrator))
  model = mjw.put_model(host)
  data = mjw.make_data(host, nworld=4)
  data.ctrl.assign(np.arange(1, 5, dtype=np.float32).reshape(4, 1))
  data.userdata.assign(np.arange(8, dtype=np.float32).reshape(4, 2))
  vel = data.qvel.numpy().copy()
  vel[:, 0] = np.arange(1, 5) * 0.05
  data.qvel.assign(vel)
  return host, model, data


def _state(host, model, data):
  sig = types.State.INTEGRATION
  state = wp.empty((4, mujoco.mj_stateSize(host, sig)), dtype=float)
  mjw.get_state(model, data, state, sig)
  return state.numpy().copy()


class WorldsTest(parameterized.TestCase):
  """Compare noncontiguous selections to the same rows of an unmasked batch."""

  @parameterized.product(integrator=["Euler", "implicitfast"], compact=[True, False])
  def test_resume(self, integrator, compact):
    host, m, d = _batch(integrator)
    _, ref, expected = _batch(integrator)
    active = wp.zeros(4, dtype=wp.bool)
    stepper = worlds.CompactStep(host, d, [1, 3]) if compact else worlds.MaskedStep(m, d, active)
    for first, second in (([3, 1], [0, 2]), ([2, 1], [3, 0]), ([2, 0], [1, 3])):
      for _ in range(3):
        mjw.step(ref, expected)
      for rows in (first, second):
        paused = np.setdiff1d(np.arange(4), rows)
        before = _state(host, m, d)
        if compact:
          stepper.select(rows)
          stepper.step(3)
        else:
          active.assign(np.isin(np.arange(4), rows))
          for _ in range(3):
            stepper.step()
          np.testing.assert_array_equal(d.solver_niter.numpy()[paused], 0)
          contacts = d.contact.worldid.numpy()[: d.nacon.numpy()[0]]
          self.assertTrue(set(contacts).issubset(rows))
        after = _state(host, m, d)
        np.testing.assert_array_equal(after[paused], before[paused])
        np.testing.assert_allclose(after[rows], _state(host, ref, expected)[rows], atol=1e-5, rtol=1e-5)
    mjw.step(m, d)
    mjw.step(ref, expected)
    np.testing.assert_allclose(_state(host, m, d), _state(host, ref, expected), atol=1e-5, rtol=1e-5)

  @parameterized.product(compact=[True, False])
  def test_preserve_geometry(self, compact):
    host, model, data = _batch()
    original = np.ones((4, host.ngeom), dtype=np.uint8)
    original[2, 1] = 0
    model.simpool_geom_enabled = wp.array(original)
    if compact:
      selected = worlds.CompactStep(host, data, [2, 0], geom_enabled=model.simpool_geom_enabled)
    else:
      selected = worlds.MaskedStep(model, data, wp.array([True, False, True, False], dtype=wp.bool))
    selected.step()
    self.assertEqual(selected.data.nacon.numpy()[0], 1)
    self.assertEqual(selected.data.contact.worldid.numpy()[0], int(compact))
    np.testing.assert_array_equal(model.simpool_geom_enabled.numpy(), original)

  def test_all_paused(self):
    host, m, d = _batch()
    before = _state(host, m, d)
    worlds.MaskedStep(m, d, wp.zeros(4, dtype=wp.bool)).step()
    np.testing.assert_array_equal(_state(host, m, d), before)
    self.assertEqual(d.nacon.numpy()[0], 0)
    np.testing.assert_array_equal(d.solver_niter.numpy(), 0)

  def test_invalid_selections(self):
    host, m, d = _batch()
    for ids in ([], [1, 1], [-1], [4], [True], [np.bool_(False)]):
      with self.assertRaises(ValueError):
        worlds.CompactStep(host, d, ids)
    compact = worlds.CompactStep(host, d, [1])
    with self.assertRaises(ValueError):
      compact.select([2, 1])
    with self.assertRaises(ValueError):
      compact.step(0)
    for active in (wp.zeros(3, dtype=wp.bool), wp.zeros(4, dtype=int)):
      with self.assertRaises(ValueError):
        worlds.MaskedStep(m, d, active)
    _, m, d = _batch("RK4")
    with self.assertRaisesRegex(ValueError, "RK4"):
      worlds.MaskedStep(m, d, wp.zeros(4, dtype=wp.bool))


if __name__ == "__main__":
  absltest.main()
