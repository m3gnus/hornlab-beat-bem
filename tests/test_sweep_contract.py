"""The completion contract of ``solve_frequencies``, driven by a fake session.

These are fault-injection tests: they assert what the sweep does with a
protocol sequence, not that the Julia worker ever emits one. The gap they
cover is that a ``completed`` event used to end the loop unconditionally, so a
completion carrying no results returned a successful, empty ``SolveResult``
instead of failing -- and several exits left the session (and, with a
persistent worker, that worker's turn) to be released by garbage collection.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from hornlab_beat_bem import GroundPlane, ObservationConfig, SolveConfig
from hornlab_beat_bem import sweep
from hornlab_beat_bem.sweep import _WARMUP_TETRAHEDRON, solve_frequencies

_ANGLES = [0.0, 90.0]


def _result_event(frequency_hz: float, *, angle_count: int = 2) -> dict:
    row = [[1.0 / (index + 1) for index in range(angle_count)]]
    block = {"real": row, "imag": [[0.0] * angle_count]}
    return {
        "type": "result",
        "result": {
            "freq_hz": frequency_hz,
            "channel_names": ["main"],
            "horizontal_pressure": block,
            "vertical_pressure": block,
            "impedance": [[1.0, 0.0]],
            "timings": {"assembly_s": 0.1, "solve_s": 0.2, "field_s": 0.3},
        },
    }


class FakeSession:
    """A ``BeatSolveSession`` stand-in that never cleans up after itself.

    The real session releases its temporary job directory and the worker lock
    from the ``finally`` of ``events()``, which only runs once that generator
    is closed. Leaving that out here is the point: ``closed`` then counts only
    the sweep's *own* explicit lifetime handling, so a return to relying on
    garbage collection fails these tests instead of passing them by accident.
    """

    instances: list["FakeSession"] = []

    def __init__(self, events: list[dict], *, metadata: dict | None = None):
        self._events = events
        self.metadata = (
            {"polar_angle_deg": list(_ANGLES)} if metadata is None else metadata
        )
        self.closed = 0
        self.cancel_requests = 0

    def factory(self):
        def build(payload, **kwargs):
            FakeSession.instances.append(self)
            return self

        return build

    def events(self):
        yield from self._events

    def request_cancel(self) -> None:
        self.cancel_requests += 1

    def close(self) -> None:
        self.closed += 1


@pytest.fixture
def mesh_path(tmp_path):
    path = tmp_path / "tetrahedron.msh"
    path.write_text(_WARMUP_TETRAHEDRON, encoding="utf-8")
    return path


@pytest.fixture
def config():
    return SolveConfig(
        observation=ObservationConfig(
            planes=["horizontal", "vertical"],
            distance_m=1.0,
            angle_min_deg=0.0,
            angle_max_deg=90.0,
            angle_count=2,
        )
    )


@pytest.fixture
def run(monkeypatch, mesh_path):
    """Run a sweep against a scripted event stream, with no Julia anywhere."""

    def _run(session: FakeSession, frequencies, config):
        monkeypatch.setattr(sweep, "discover_julia", lambda *a, **k: "/fake/julia")
        monkeypatch.setattr(sweep, "BeatSolveSession", session.factory())
        return solve_frequencies(mesh_path, frequencies, config)

    return _run


def test_complete_sweep_returns_every_requested_frequency(run, config):
    session = FakeSession(
        [_result_event(500.0), _result_event(1000.0), {"type": "completed"}]
    )
    result = run(session, [500.0, 1000.0], config)

    assert result.frequencies_hz.tolist() == [500.0, 1000.0]
    assert result.pressure_complex.shape == (2, 2, 2)
    assert result.cancelled is False
    assert result.requested_frequency_count == 2
    assert result.is_partial is False
    assert session.closed == 1


def test_completion_without_any_result_is_refused(run, config):
    """The injected sequence from the review: `completed`, nothing solved."""

    session = FakeSession([{"type": "completed"}])
    with pytest.raises(RuntimeError, match="completion with 0 of 1"):
        run(session, [1000.0], config)
    assert session.closed == 1


def test_completion_missing_one_frequency_is_refused(run, config):
    session = FakeSession([_result_event(500.0), {"type": "completed"}])
    with pytest.raises(RuntimeError, match="completion with 1 of 2"):
        run(session, [500.0, 1000.0], config)
    assert session.closed == 1


def test_cancellation_returns_an_explicitly_marked_partial_result(run, config):
    session = FakeSession([_result_event(500.0), {"type": "cancelled"}])
    result = run(session, [500.0, 1000.0], config)

    assert result.frequencies_hz.tolist() == [500.0]
    assert result.pressure_complex.shape == (1, 2, 2)
    assert result.cancelled is True
    assert result.requested_frequency_count == 2
    assert result.is_partial is True
    assert session.closed == 1


def test_cancellation_after_the_last_frequency_is_complete_but_marked(run, config):
    session = FakeSession([_result_event(500.0), {"type": "cancelled"}])
    result = run(session, [500.0], config)

    assert result.cancelled is True
    assert result.is_partial is False


def test_a_stream_that_ends_without_a_terminal_event_is_refused(run, config):
    session = FakeSession([_result_event(500.0)])
    with pytest.raises(RuntimeError, match="without a completed or cancelled"):
        run(session, [500.0, 1000.0], config)
    assert session.closed == 1


def test_an_empty_stream_is_refused_rather_than_returning_nothing(run, config):
    session = FakeSession([])
    with pytest.raises(RuntimeError, match="without a completed or cancelled"):
        run(session, [1000.0], config)
    assert session.closed == 1


def test_pressure_rows_that_do_not_match_the_angle_grid_are_refused(run, config):
    session = FakeSession([_result_event(500.0, angle_count=3), {"type": "completed"}])
    with pytest.raises(RuntimeError, match="angle grid does not match"):
        run(session, [500.0], config)
    assert session.closed == 1


def test_more_results_than_frequencies_are_refused(run, config):
    session = FakeSession(
        [_result_event(500.0), _result_event(1000.0), {"type": "completed"}]
    )
    with pytest.raises(RuntimeError, match="more results than requested"):
        run(session, [500.0], config)
    assert session.closed == 1


def test_a_frequency_echoed_out_of_order_is_refused(run, config):
    session = FakeSession([_result_event(1000.0), {"type": "completed"}])
    with pytest.raises(RuntimeError, match="out of order"):
        run(session, [500.0], config)
    assert session.closed == 1


def test_missing_initialization_metadata_closes_the_session(run, config):
    session = FakeSession([{"type": "completed"}], metadata={})
    session.metadata = None
    with pytest.raises(RuntimeError, match="no initialization metadata"):
        run(session, [1000.0], config)
    assert session.closed == 1


def test_metadata_without_angles_closes_the_session(run, config):
    session = FakeSession([{"type": "completed"}], metadata={"polar_angle_deg": []})
    with pytest.raises(RuntimeError, match="no observation angles"):
        run(session, [1000.0], config)
    assert session.closed == 1


def test_a_raising_progress_callback_closes_the_session(run, mesh_path):
    def explode(index, total, frequency_hz):
        raise KeyboardInterrupt("user quit mid-sweep")

    config = SolveConfig(
        observation=ObservationConfig(angle_count=2, angle_max_deg=90.0),
        progress_callback=explode,
    )
    session = FakeSession([_result_event(500.0), {"type": "completed"}])
    with pytest.raises(KeyboardInterrupt):
        run(session, [500.0], config)
    assert session.closed == 1


def test_a_raising_result_callback_closes_the_session(run, mesh_path):
    def explode(index, frequency_hz, entry):
        raise RuntimeError("consumer failed while plotting")

    config = SolveConfig(
        observation=ObservationConfig(angle_count=2, angle_max_deg=90.0),
        on_frequency_result=explode,
    )
    session = FakeSession([_result_event(500.0), {"type": "completed"}])
    with pytest.raises(RuntimeError, match="consumer failed"):
        run(session, [500.0], config)
    assert session.closed == 1


def test_a_result_callback_returning_false_asks_the_solver_to_stop(run, config):
    session = FakeSession(
        [_result_event(500.0), {"type": "cancelled"}]
    )
    config.on_frequency_result = lambda index, frequency_hz, entry: False
    result = run(session, [500.0, 1000.0], config)

    assert session.cancel_requests == 1
    assert result.cancelled is True
    assert result.is_partial is True


def test_the_returned_result_carries_the_normalized_directivity(run, config):
    session = FakeSession([_result_event(500.0), {"type": "completed"}])
    result = run(session, [500.0], config)

    # The fake's wire row is 1 and 0.5 Pa per unit velocity; the sweep
    # rescales it to unit acceleration, which moves the absolute level and
    # must leave the pattern alone.
    assert result.directivity_db[0, 0].tolist() == pytest.approx([0.0, -6.0205999132])
    absolute = 20.0 * np.log10(np.abs(result.pressure_complex) / 20e-6)
    assert result.spl_db == pytest.approx(absolute)
    assert result.spl_db[0, 0, 0] == pytest.approx(24.0364026333)


@pytest.mark.parametrize(
    ("overrides", "copies"),
    [
        pytest.param({}, 1, id="full"),
        pytest.param({"native_symmetry_plane": "yz"}, 2, id="half"),
        pytest.param({"native_symmetry_plane": "yz+xz"}, 4, id="quarter"),
        # A ground image is fictitious, so it adds no second radiator.
        pytest.param(
            {"ground_plane": GroundPlane(enabled=True, axis="y", height_m=1.0)},
            1,
            id="ground",
        ),
    ],
)
def test_the_wire_force_becomes_the_mean_source_pressure(run, config, overrides, copies):
    """Size and phase of the impedance, against numbers written out here.

    The solver sends ``[Re(F)/2, -Im(F)/2]`` with ``F = 10 * copies * sum(p * area)``
    per unit velocity. Nothing below reads the package's own factors: a wrong one
    leaves the pressure field right and the impedance wrong.
    """

    events = [_result_event(500.0), _result_event(1000.0), {"type": "completed"}]
    events[0]["result"]["impedance"] = [[3.5, -1.25]]
    events[1]["result"]["impedance"] = [[-0.75, 2.0]]
    forces = np.array([7.0 + 2.5j, -1.5 - 4.0j])
    # Three right triangles with 0.08 m legs and the face that closes them.
    source_area = 0.08**2 * (3.0 + np.sqrt(3.0)) / 2.0
    omega = 2.0 * np.pi * np.array([500.0, 1000.0])
    per_velocity = forces / (10.0 * copies * source_area)

    result = run(FakeSession(events), [500.0, 1000.0], dataclasses.replace(config, **overrides))

    np.testing.assert_allclose(result.impedance, per_velocity / (-1j * omega), rtol=1e-9)
    # Waveguide Generator maps it back to its own unit-velocity, conjugated
    # impedance this way.
    rho_c = 1.2041 * 343.0
    np.testing.assert_allclose(
        np.conjugate(-1j * omega * result.impedance) / rho_c,
        np.conjugate(per_velocity) / rho_c,
        rtol=1e-9,
    )


_SPHERE_THETA_DEG = np.repeat([0.0, 90.0, 180.0], 4)
_SPHERE_PHI_DEG = np.tile([0.0, 90.0, 180.0, 270.0], 3)


def _block(values) -> dict:
    values = np.asarray(values)
    return {"real": values.real.tolist(), "imag": values.imag.tolist()}


def _field_event(frequency_hz: float, seed: int) -> tuple[dict, dict]:
    """A result event in which every complex field is distinguishable."""

    rng = np.random.default_rng(seed)

    def field(size):
        return rng.normal(size=size) + 1j * rng.normal(size=size)

    # Four vertices and four faces in the mesh; the lengths differ here so a
    # swap of the P1 and DP0 vectors cannot go unnoticed.
    fields = {
        "horizontal": field(2),
        "vertical": field(2),
        "sphere": field(12),
        "surface": field(4),
        "neumann": field(5),
    }
    event = _result_event(frequency_hz)
    event["result"].update(
        horizontal_pressure=_block([fields["horizontal"]]),
        vertical_pressure=_block([fields["vertical"]]),
        sphere_pressure=_block([fields["sphere"]]),
        surface_pressure=_block(fields["surface"]),
        surface_neumann=_block(fields["neumann"]),
    )
    return event, fields


def _sphere_metadata(theta_deg=_SPHERE_THETA_DEG, phi_deg=_SPHERE_PHI_DEG) -> dict:
    return {
        "polar_angle_deg": list(_ANGLES),
        "sphere_metadata": {
            "theta_polar_rad": np.radians(theta_deg).astype(np.float32).tolist(),
            "phi_azimuth_rad": np.radians(phi_deg).astype(np.float32).tolist(),
        },
    }


@pytest.fixture
def field_config(config):
    observation = dataclasses.replace(config.observation, sphere_grid=(3, 4))
    return dataclasses.replace(config, observation=observation, surface_traces=True)


def test_every_field_is_rescaled_to_acceleration_in_its_own_order(run, field_config):
    first, first_fields = _field_event(500.0, 1)
    second, second_fields = _field_event(1000.0, 2)
    session = FakeSession([first, second, {"type": "completed"}], metadata=_sphere_metadata())

    result = run(session, [500.0, 1000.0], field_config)

    # The requested float64 grid, not the solver's Float32 echo of it.
    assert result.sphere_theta_deg.tolist() == _SPHERE_THETA_DEG.tolist()
    assert result.sphere_phi_deg.tolist() == _SPHERE_PHI_DEG.tolist()
    for row, (frequency_hz, fields) in enumerate(
        [(500.0, first_fields), (1000.0, second_fields)]
    ):
        # v = a / (-i omega), written as +i / omega.
        scale = 1j / (2.0 * np.pi * frequency_hz)
        for returned, name in (
            (result.pressure_complex[row, 0], "horizontal"),
            (result.pressure_complex[row, 1], "vertical"),
            (result.sphere_pressure_complex[row], "sphere"),
            (result.surface_pressure_complex[row], "surface"),
            (result.surface_neumann_complex[row], "neumann"),
        ):
            np.testing.assert_allclose(returned, fields[name] * scale, rtol=1e-12)
    assert session.closed == 1


def test_a_surface_trace_that_changes_length_is_refused(run, field_config):
    first, _ = _field_event(500.0, 1)
    second, fields = _field_event(1000.0, 2)
    second["result"]["surface_pressure"] = _block(fields["surface"][:-1])
    session = FakeSession([first, second, {"type": "completed"}], metadata=_sphere_metadata())
    with pytest.raises(RuntimeError, match="trace length changed"):
        run(session, [500.0, 1000.0], field_config)
    assert session.closed == 1


@pytest.mark.parametrize(
    "echo",
    [
        pytest.param({"theta_deg": np.tile([0.0, 90.0, 180.0], 4)}, id="theta"),
        pytest.param({"phi_deg": np.repeat([0.0, 90.0, 180.0, 270.0], 3)}, id="phi"),
    ],
)
def test_a_sphere_grid_echoed_in_another_order_is_refused(run, field_config, echo):
    event, _ = _field_event(500.0, 1)
    session = FakeSession([event, {"type": "completed"}], metadata=_sphere_metadata(**echo))
    with pytest.raises(RuntimeError, match="theta-major layout"):
        run(session, [500.0], field_config)
    assert session.closed == 1


def test_an_ineffective_named_origin_is_refused_before_a_session_is_built(
    monkeypatch, mesh_path, config
):
    """The B2 guard at the sweep entry point, not only at construction.

    ``SolveConfig.__post_init__`` refuses a named observation origin without a
    frame, and ``tests/test_config.py`` covers that plus the helper being
    re-callable after mutation. What is only covered here is the ordering:
    ``solve_frequencies`` re-checks, and it must do so before it resolves
    Julia or constructs a session, or a caller who dropped the frame after
    construction pays for a worker start to be told no.
    """

    from hornlab_beat_bem import ObservationFrame

    # Construct the way a caller legitimately can, then drop the frame: this
    # is the mutation the constructor cannot see.
    config.observation.origin = "throat"
    config.frame_override = ObservationFrame(
        axis=np.array([0.0, 0.0, 1.0]),
        origin=np.zeros(3),
        u=np.array([1.0, 0.0, 0.0]),
        v=np.array([0.0, 1.0, 0.0]),
    )
    config.frame_override = None

    def refuse_to_discover(*args, **kwargs):
        raise AssertionError("Julia was resolved before the origin was checked")

    def refuse_to_build(*args, **kwargs):
        raise AssertionError("a session was built before the origin was checked")

    monkeypatch.setattr(sweep, "discover_julia", refuse_to_discover)
    monkeypatch.setattr(sweep, "BeatSolveSession", refuse_to_build)
    with pytest.raises(NotImplementedError, match="needs an explicit frame_override"):
        solve_frequencies(mesh_path, [500.0], config)
