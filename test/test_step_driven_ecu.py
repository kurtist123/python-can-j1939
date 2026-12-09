from __future__ import annotations

import pytest
import can
import j1939


def test_service_rejected_when_threads_running():
    """service() must raise RuntimeError if ECU has background threads enabled."""
    ecu = j1939.ElectronicControlUnit(send_message=lambda *a, **kw: None, start_threads=True)
    try:
        with pytest.raises(RuntimeError, match="service\\(\\) cannot be invoked when background threads are running"):
            ecu.service(1.0)
    finally:
        ecu.stop()


def test_step_driven_ecu_no_background_threads():
    """When start_threads=False, background threads are not instantiated or started."""
    ecu = j1939.ElectronicControlUnit(send_message=lambda *a, **kw: None, start_threads=False)
    try:
        assert ecu._start_threads is False
        assert ecu._protocol_thread is None
        assert ecu._timer_thread is None
        assert ecu._dispatch_thread is None
        assert ecu._protocol_wakeup_queue is None
        assert ecu._timer_wakeup_queue is None
    finally:
        ecu.stop()


def test_periodic_timer_fires_at_cadence_with_fake_clock():
    """With fake time source and start_threads=False, periodic timer fires at cadence via service()."""
    sim_time = 100.0

    def fake_time_source() -> float:
        return sim_time

    ecu = j1939.ElectronicControlUnit(
        send_message=lambda *a, **kw: None,
        time_source=fake_time_source,
        start_threads=False,
    )
    try:
        fired_times = []

        def timer_cb(cookie):
            fired_times.append((cookie, sim_time))
            return True  # reschedule

        ecu.add_timer(0.050, timer_cb, cookie="timer_50ms")

        # Step time before deadline: should not fire
        sim_time = 100.020
        ecu.service(sim_time)
        assert len(fired_times) == 0

        # Step time to first deadline: 100.050
        sim_time = 100.050
        ecu.service(sim_time)
        assert len(fired_times) == 1
        assert fired_times[-1] == ("timer_50ms", 100.050)

        # Step time to second deadline: 100.100
        sim_time = 100.100
        ecu.service(sim_time)
        assert len(fired_times) == 2
        assert fired_times[-1] == ("timer_50ms", 100.100)

        # Step time past multiple deadlines (e.g. advance by 150ms to 100.250)
        # Rescheduling loop prevents burst catch-up by advancing deadline >= now
        sim_time = 100.250
        ecu.service(sim_time)
        assert len(fired_times) == 3
        assert fired_times[-1] == ("timer_50ms", 100.250)
    finally:
        ecu.stop()


def test_received_frame_reaches_subscriber_via_service():
    """Received frames fed via notify() reach subscribers upon calling service()."""
    ecu = j1939.ElectronicControlUnit(
        send_message=lambda *a, **kw: None,
        start_threads=False,
    )
    received = []

    def subscriber_cb(priority, pgn, sa, timestamp, data):
        received.append((priority, pgn, sa, timestamp, list(data)))

    ecu.subscribe(subscriber_cb)

    try:
        # Feed CAN message into ECU
        # PGN 65202 (0x00FEB201 -> SA=1, PGN=65202/0xFEB2, priority=6/0x18...)
        # 29-bit CAN ID for PGN 0xFEB2, Priority 6, Source 1: (6 << 26) | (0xFEB2 << 8) | 1 = 0x18FEB201
        can_id = 0x18FEB201
        data = bytearray([10, 20, 30, 40, 50, 60, 70, 80])
        timestamp = 123.456

        ecu.notify(can_id, data, timestamp)

        # Before service(): message is in dispatch_queue, subscriber has not been called
        assert len(received) == 0
        assert ecu._dispatch_queue.qsize() == 1

        # Run service step
        ecu.service(123.456)

        # Subscriber should now have received the message
        assert len(received) == 1
        priority, pgn, sa, ts, payload = received[0]
        assert pgn == 65202
        assert sa == 1
        assert ts == 123.456
        assert payload == [10, 20, 30, 40, 50, 60, 70, 80]
        assert ecu._dispatch_queue.qsize() == 0
    finally:
        ecu.stop()


def test_one_shot_timer_does_not_reschedule():
    """A timer callback returning False (or None) is removed and does not refire."""
    sim_time = 10.0

    def fake_time_source() -> float:
        return sim_time

    ecu = j1939.ElectronicControlUnit(
        send_message=lambda *a, **kw: None,
        time_source=fake_time_source,
        start_threads=False,
    )
    try:
        fired_count = 0

        def oneshot_cb(cookie):
            nonlocal fired_count
            fired_count += 1
            return False  # Do not reschedule

        ecu.add_timer(1.0, oneshot_cb)

        sim_time = 11.0
        ecu.service(sim_time)
        assert fired_count == 1

        sim_time = 12.0
        ecu.service(sim_time)
        assert fired_count == 1
    finally:
        ecu.stop()


def test_callback_exception_does_not_break_service():
    """An exception in one timer callback does not prevent subsequent timers from firing."""
    sim_time = 0.0

    def fake_time_source() -> float:
        return sim_time

    ecu = j1939.ElectronicControlUnit(
        send_message=lambda *a, **kw: None,
        time_source=fake_time_source,
        start_threads=False,
    )
    try:
        good_fired = []

        def bad_cb(cookie):
            raise ValueError("Something went wrong in timer callback")

        def good_cb(cookie):
            good_fired.append(cookie)
            return False

        ecu.add_timer(1.0, bad_cb, cookie="bad")
        ecu.add_timer(1.0, good_cb, cookie="good")

        sim_time = 1.0
        ecu.service(sim_time)

        assert good_fired == ["good"]
    finally:
        ecu.stop()


def test_remove_timer_step_driven():
    """remove_timer removes entries cleanly in step-driven mode."""
    sim_time = 0.0

    def fake_time_source() -> float:
        return sim_time

    ecu = j1939.ElectronicControlUnit(
        send_message=lambda *a, **kw: None,
        time_source=fake_time_source,
        start_threads=False,
    )
    try:
        fired = []

        def cb(cookie):
            fired.append(cookie)
            return True

        ecu.add_timer(1.0, cb, cookie="cancelled")
        ecu.remove_timer(cb)

        sim_time = 2.0
        ecu.service(sim_time)
        assert len(fired) == 0
    finally:
        ecu.stop()
