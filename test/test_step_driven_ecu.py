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


def test_multiple_timers_identical_deadlines_insertion_order():
    """Multiple timers registered with the identical deadline fire in registration order."""
    sim_time = 0.0

    def fake_time_source() -> float:
        return sim_time

    ecu = j1939.ElectronicControlUnit(
        send_message=lambda *a, **kw: None,
        time_source=fake_time_source,
        start_threads=False,
    )
    try:
        fired_order = []

        def make_cb(label):
            def cb(cookie):
                fired_order.append(label)
                return False
            return cb

        for i in range(10):
            ecu.add_timer(1.0, make_cb(f"timer_{i}"), cookie=f"timer_{i}")

        sim_time = 1.0
        ecu.service(sim_time)

        assert fired_order == [f"timer_{i}" for i in range(10)]
    finally:
        ecu.stop()


def test_large_burst_incoming_can_messages_drained_in_single_step():
    """A burst of hundreds of incoming CAN messages in dispatch queue are fully drained in one service() call."""
    sim_time = 0.0

    def fake_time_source() -> float:
        return sim_time

    ecu = j1939.ElectronicControlUnit(
        send_message=lambda *a, **kw: None,
        time_source=fake_time_source,
        start_threads=False,
    )
    try:
        received_msgs = []

        def subscriber_cb(priority, pgn, sa, timestamp, data):
            received_msgs.append((pgn, sa, timestamp, bytes(data)))

        ecu.subscribe(subscriber_cb)

        # Enqueue 500 messages
        burst_count = 500
        for i in range(burst_count):
            can_id = 0x18FEB200 | (i % 250)
            data = bytearray([i % 256, (i * 2) % 256, 0, 0, 0, 0, 0, 0])
            ecu.notify(can_id, data, float(i))

        assert ecu._dispatch_queue.qsize() == burst_count
        assert len(received_msgs) == 0

        ecu.service(100.0)

        assert ecu._dispatch_queue.qsize() == 0
        assert len(received_msgs) == burst_count
        for i in range(burst_count):
            pgn, sa, ts, payload = received_msgs[i]
            assert pgn == 65202
            assert sa == (i % 250)
            assert ts == float(i)
            assert payload == bytes([i % 256, (i * 2) % 256, 0, 0, 0, 0, 0, 0])
    finally:
        ecu.stop()


def test_service_fast_path_empty_and_idle():
    """service(now) executes cleanly and quickly when idle (empty queue, no timers, no transfers)."""
    ecu = j1939.ElectronicControlUnit(
        send_message=lambda *a, **kw: None,
        start_threads=False,
    )
    try:
        assert ecu._dispatch_queue.empty()
        assert not ecu.has_active_transfers()
        assert len(ecu._timer_events) == 0

        # Calling service() across multiple time points should be a no-op
        for t in [0.0, 0.01, 0.02, 10.0, 100.0]:
            ecu.service(t)
    finally:
        ecu.stop()


def test_service_fast_path_unexpired_timer():
    """service(now) does not fire or modify future timers on the min-heap."""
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
            fired.append((cookie, sim_time))
            return True

        ecu.add_timer(10.0, cb, cookie="future_timer")
        assert len(ecu._timer_events) == 1
        assert ecu._timer_events[0][0] == 10.0

        # Step time before deadline (fast-path early exit)
        for t in [0.0, 1.0, 5.0, 9.999]:
            sim_time = t
            ecu.service(sim_time)
            assert len(fired) == 0
            assert len(ecu._timer_events) == 1

        # Step time to deadline (fires)
        sim_time = 10.0
        ecu.service(sim_time)
        assert len(fired) == 1
        assert fired[0] == ("future_timer", 10.0)
    finally:
        ecu.stop()


def test_has_active_transfers_j1939_21():
    """has_active_transfers() accurately reflects active TP/BAM buffers in J1939-21."""
    import time
    sent_frames = []

    def dummy_send(can_id, extended, data, fd_format=False):
        sent_frames.append((can_id, extended, list(data)))

    ecu = j1939.ElectronicControlUnit(
        data_link_layer="j1939-21",
        send_message=dummy_send,
        start_threads=False,
    )
    try:
        assert ecu.has_active_transfers() is False
        assert ecu.j1939_dll.has_active_transfers() is False

        # Send multi-packet BAM (> 8 bytes)
        payload = list(range(20))
        # PGN 0xFECA (DM1), global destination
        ecu.send_pgn(0, 0xFE, 0xCA, 6, 0x01, payload)

        assert ecu.has_active_transfers() is True
        assert ecu.j1939_dll.has_active_transfers() is True

        # Advance until BAM completes (using wall-clock monotonic offset since DLL uses time.monotonic)
        base_now = time.monotonic()
        for i in range(10):
            ecu.service(base_now + 0.1 * (i + 1))

        assert ecu.has_active_transfers() is False
        assert ecu.j1939_dll.has_active_transfers() is False
    finally:
        ecu.stop()


def test_has_active_transfers_j1939_22():
    """has_active_transfers() accurately reflects active TP/BAM/Multi-PG buffers in J1939-22."""
    import time
    sent_frames = []

    def dummy_send(can_id, extended, data, fd_format=False):
        sent_frames.append((can_id, extended, list(data)))

    ecu = j1939.ElectronicControlUnit(
        data_link_layer="j1939-22",
        send_message=dummy_send,
        start_threads=False,
    )
    try:
        assert ecu.has_active_transfers() is False
        assert ecu.j1939_dll.has_active_transfers() is False

        # Send multi-packet BAM (> 60 bytes for j1939-22)
        payload = list(range(100))
        ecu.send_pgn(0, 0xFE, 0xCA, 6, 0x01, payload)

        assert ecu.has_active_transfers() is True
        assert ecu.j1939_dll.has_active_transfers() is True

        # Advance until BAM completes (using wall-clock monotonic offset since DLL uses time.monotonic)
        base_now = time.monotonic()
        for i in range(10):
            ecu.service(base_now + 0.1 * (i + 1))

        assert ecu.has_active_transfers() is False
        assert ecu.j1939_dll.has_active_transfers() is False
    finally:
        ecu.stop()


def test_dll_async_job_thread_fast_return():
    """async_job_thread returns now + 5.0 immediately when idle in both DLLs."""
    from j1939.j1939_21 import J1939_21
    from j1939.j1939_22 import J1939_22

    dll21 = J1939_21(
        send_message=lambda *a, **k: None,
        job_thread_wakeup=lambda: None,
        notify_subscribers=lambda *a: None,
        max_cmdt_packets=1,
        minimum_tp_rts_cts_dt_interval=None,
        minimum_tp_bam_dt_interval=None,
        ecu_is_message_acceptable=lambda dest: False,
    )
    dll22 = J1939_22(
        send_message=lambda *a, **k: None,
        job_thread_wakeup=lambda: None,
        notify_subscribers=lambda *a: None,
        max_cmdt_packets=1,
        minimum_tp_rts_cts_dt_interval=None,
        minimum_tp_bam_dt_interval=None,
        ecu_is_message_acceptable=lambda dest: False,
    )

    assert dll21.async_job_thread(42.0) == 47.0
    assert dll22.async_job_thread(42.0) == 47.0


def test_simultaneous_timers_fifo_order_and_reschedule():
    """Multiple timers expiring at the exact same deadline fire in FIFO registration order."""
    sim_time = 0.0

    def fake_time_source() -> float:
        return sim_time

    ecu = j1939.ElectronicControlUnit(
        send_message=lambda *a, **kw: None,
        time_source=fake_time_source,
        start_threads=False,
    )
    try:
        call_order = []
        num_timers = 50

        for i in range(num_timers):
            def make_cb(idx):
                def cb(cookie):
                    call_order.append((idx, cookie))
                    return (idx % 2 == 0)  # reschedule only even timers
                return cb
            ecu.add_timer(10.0, make_cb(i), cookie=f"cookie_{i}")

        assert len(ecu._timer_events) == num_timers

        # Step right before deadline
        sim_time = 9.999
        ecu.service(sim_time)
        assert len(call_order) == 0

        # Step at deadline
        sim_time = 10.0
        ecu.service(sim_time)
        assert len(call_order) == num_timers

        # Verify strict FIFO registration ordering
        for expected_idx, (actual_idx, cookie) in enumerate(call_order):
            assert actual_idx == expected_idx
            assert cookie == f"cookie_{expected_idx}"

        # Rescheduled timers: exactly 25 timers in heap with deadline 20.0
        assert len(ecu._timer_events) == num_timers // 2
        for entry in ecu._timer_events:
            assert entry[0] == 20.0
    finally:
        ecu.stop()


def test_timer_callback_exception_does_not_abort_subsequent_timers():
    """An exception raised inside a timer callback is caught/logged and does not abort remaining timers."""
    sim_time = 0.0

    def fake_time_source() -> float:
        return sim_time

    ecu = j1939.ElectronicControlUnit(
        send_message=lambda *a, **kw: None,
        time_source=fake_time_source,
        start_threads=False,
    )
    try:
        executed = []

        def failing_cb(cookie):
            executed.append(f"failing_{cookie}")
            raise ValueError("Deliberate failure in callback")

        def normal_cb(cookie):
            executed.append(f"normal_{cookie}")
            return False

        ecu.add_timer(5.0, failing_cb, cookie=1)
        ecu.add_timer(5.0, normal_cb, cookie=2)
        ecu.add_timer(5.0, failing_cb, cookie=3)
        ecu.add_timer(5.0, normal_cb, cookie=4)

        sim_time = 5.0
        ecu.service(sim_time)

        assert executed == ["failing_1", "normal_2", "failing_3", "normal_4"]
        assert len(ecu._timer_events) == 0
    finally:
        ecu.stop()


def test_reentrant_timer_registration_within_callback():
    """Callbacks can safely register new immediate and future timers reentrantly during service()."""
    sim_time = 0.0

    def fake_time_source() -> float:
        return sim_time

    ecu = j1939.ElectronicControlUnit(
        send_message=lambda *a, **kw: None,
        time_source=fake_time_source,
        start_threads=False,
    )
    try:
        events = []

        def inner_cb(cookie):
            events.append(f"inner_{cookie}")
            return False

        def outer_cb(cookie):
            events.append(f"outer_{cookie}")
            ecu.add_timer(5.0, inner_cb, cookie="future")
            ecu.add_timer(0.0, inner_cb, cookie="immediate")
            return False

        ecu.add_timer(2.0, outer_cb, cookie="start")
        sim_time = 2.0
        ecu.service(sim_time)

        assert "outer_start" in events
        assert "inner_immediate" in events
        assert len(ecu._timer_events) == 1
        assert ecu._timer_events[0][0] == 7.0

        sim_time = 7.0
        ecu.service(sim_time)
        assert "inner_future" in events
    finally:
        ecu.stop()



