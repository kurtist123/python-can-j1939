from __future__ import annotations

import logging
import threading
import time
from typing import Callable, List, Tuple

import pytest

import j1939
from test.helpers.feeder import AcceptAllCA


class StepDrivenFixture:
    """Helper environment for step-driven / simulated time DM14/DM15/DM16 tests."""

    def __init__(self, step_size: float = 0.01, start_threads: bool = False):
        self.sim_time = 0.0
        self.step_size = step_size
        self.sent_messages: list[tuple[int, list[int]]] = []
        self.injected_responses: list[tuple[int, list[int]]] = []
        self.step_hooks: list[Callable[[float], None]] = []

        def fake_time_source() -> float:
            return self.sim_time

        def send_message(
            can_id: int,
            extended_id: bool,
            data: list | bytearray,
            fd_format: bool = False,
        ):
            self.sent_messages.append((can_id, list(data)))

        self.ecu = j1939.ElectronicControlUnit(
            send_message=send_message,
            time_source=fake_time_source,
            wait_until=self.wait_until,
            start_threads=start_threads,
        )
        self.ca = AcceptAllCA(
            None, device_address_preferred=0xF9, bypass_address_claim=True
        )
        self.ecu.add_ca(controller_application=self.ca)

    def wait_until(self, predicate: Callable[[], bool], timeout: float) -> bool:
        """Step-driven wait_until provider.

        Steps virtual time and feeds queued incoming CAN messages through notify()
        and drives ECU service(sim_time) until predicate() is True or timeout expires.
        """
        if predicate():
            return True
        if timeout <= 0:
            return False

        deadline = self.sim_time + timeout
        while self.sim_time < deadline:
            self.sim_time = min(self.sim_time + self.step_size, deadline)
            if self.injected_responses:
                can_id, data = self.injected_responses.pop(0)
                self.ecu.notify(can_id, bytearray(data), self.sim_time)
            for hook in self.step_hooks:
                hook(self.sim_time)
            self.ecu.service(self.sim_time)
            if predicate():
                return True
        return bool(predicate())

    def stop(self):
        self.ecu.stop()


# ---------------------------------------------------------------------------
# 1. DM14 Write Completion via service()
# ---------------------------------------------------------------------------

def test_dm14_write_completion_step_driven():
    """Verify DM14 write finishes successfully via step-driven service() and transmitted frames match."""
    fixture = StepDrivenFixture(step_size=0.01)
    try:
        dm14 = j1939.Dm14Query(fixture.ca)

        # Responses to feed during wait_until:
        # 1. DM15 proceed response (status=PROCEED, length=4, seed=0xFFFF)
        dm15_proceed = [0x04, 0x11, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF]
        # 2. DM15 operation completed (status=OPERATION_COMPLETED)
        dm15_complete = [0x00, 0x19, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF]

        fixture.injected_responses = [
            (0x18D8F9D4, dm15_proceed),
            (0x18D8F9D4, dm15_complete),
        ]

        # Destination address 0xD4, direct=1, address=0x91000007, 4 data bytes
        values = [0x11, 0x22, 0x33, 0x44]
        dm14.write(
            dest_address=0xD4,
            direct=1,
            address=0x91000007,
            values=values,
            object_byte_size=1,
            max_timeout=1.0,
        )

        # Verify transmitted CAN frames:
        # 1. DM14 write request: object_count=4, direct=1, cmd=WRITE(2) -> 0x15, addr=0x91000007, user_level=7
        # 2. DM16 data transfer: length=4, data=[0x11, 0x22, 0x33, 0x44]
        # 3. DM14 operation completed confirmation: object_count=1, cmd=OPERATION_COMPLETED(4) -> 0x19, user_level=0xFFFF
        assert len(fixture.sent_messages) == 3

        # Message 1: DM14 write request
        msg1_id, msg1_data = fixture.sent_messages[0]
        assert msg1_id == 0x18D9D4F9
        assert msg1_data == [0x04, 0x15, 0x07, 0x00, 0x00, 0x91, 0x07, 0x00]

        # Message 2: DM16 data frame
        msg2_id, msg2_data = fixture.sent_messages[1]
        assert (msg2_id & 0x00FFFFFF) == 0x00D7D4F9  # PGN DM16 = 0xD700
        assert msg2_data == [0x04, 0x11, 0x22, 0x33, 0x44]

        # Message 3: DM14 operation complete
        msg3_id, msg3_data = fixture.sent_messages[2]
        assert msg3_id == 0x18D9D4F9
        assert msg3_data == [0x01, 0x19, 0x07, 0x00, 0x00, 0x91, 0xFF, 0xFF]

        # Queues should be cleanly drained
        assert dm14.data_queue.empty()
        assert dm14.exception_queue.empty()
    finally:
        fixture.stop()


def test_memory_access_write_completion_step_driven():
    """Verify write() through MemoryAccess high-level interface in step-driven mode."""
    fixture = StepDrivenFixture(step_size=0.01)
    try:
        mem = j1939.MemoryAccess(fixture.ca, start_threads=False)

        dm15_proceed = [0x04, 0x11, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF]
        dm15_complete = [0x00, 0x19, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF]
        fixture.injected_responses = [
            (0x18D8F9D4, dm15_proceed),
            (0x18D8F9D4, dm15_complete),
        ]

        mem.write(
            dest_address=0xD4,
            direct=1,
            address=0x91000007,
            values=[0x11, 0x22, 0x33, 0x44],
            object_byte_size=1,
            max_timeout=1.0,
        )

        assert len(fixture.sent_messages) == 3
        assert mem.query.data_queue.empty()
        assert mem.query.exception_queue.empty()
    finally:
        mem.stop()
        fixture.stop()


# ---------------------------------------------------------------------------
# 2. DM14 Read Returning DM16 Data
# ---------------------------------------------------------------------------

def test_dm14_read_returning_raw_dm16_data():
    """Verify DM14 read returns raw bytearray from DM16 data frame in step-driven mode."""
    fixture = StepDrivenFixture(step_size=0.01)
    try:
        dm14 = j1939.Dm14Query(fixture.ca)

        # Injected response sequence:
        # 1. DM15 proceed response (length=4, seed=0xFFFF)
        # 2. DM16 data frame with 4 bytes [0xAA, 0xBB, 0xCC, 0xDD]
        # 3. DM15 operation complete response
        dm15_proceed = [0x04, 0x11, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF]
        dm16_data = [0x04, 0xAA, 0xBB, 0xCC, 0xDD]
        dm15_complete = [0x00, 0x19, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF]

        fixture.injected_responses = [
            (0x18D8F9D4, dm15_proceed),
            (0x1CD7F9D4, dm16_data),
            (0x18D8F9D4, dm15_complete),
        ]

        raw_bytes = dm14.read(
            dest_address=0xD4,
            direct=1,
            address=0x92000007,
            object_count=4,
            return_raw_bytes=True,
            max_timeout=1.0,
        )

        assert raw_bytes == bytearray([0xAA, 0xBB, 0xCC, 0xDD])

        # Verify transmitted frames: DM14 read request, followed by DM14 complete
        assert len(fixture.sent_messages) == 2
        # Message 1: DM14 read request
        msg1_id, msg1_data = fixture.sent_messages[0]
        assert msg1_id == 0x18D9D4F9
        assert msg1_data == [0x04, 0x13, 0x07, 0x00, 0x00, 0x92, 0x07, 0x00]

        # Message 2: DM14 operation completed confirmation
        msg2_id, msg2_data = fixture.sent_messages[1]
        assert msg2_id == 0x18D9D4F9
        assert msg2_data == [0x01, 0x19, 0x07, 0x00, 0x00, 0x92, 0xFF, 0xFF]

        assert dm14.data_queue.empty()
        assert dm14.exception_queue.empty()
    finally:
        fixture.stop()


def test_dm14_read_returning_decoded_values():
    """Verify DM14 read returns decoded integer values when return_raw_bytes is False."""
    fixture = StepDrivenFixture(step_size=0.01)
    try:
        dm14 = j1939.Dm14Query(fixture.ca)

        dm15_proceed = [0x01, 0x11, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF]
        # 1 object of 4 bytes (little endian: 0xAABBCCDD -> [0xDD, 0xCC, 0xBB, 0xAA])
        dm16_data = [0x04, 0xDD, 0xCC, 0xBB, 0xAA]
        dm15_complete = [0x00, 0x19, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF]

        fixture.injected_responses = [
            (0x18D8F9D4, dm15_proceed),
            (0x1CD7F9D4, dm16_data),
            (0x18D8F9D4, dm15_complete),
        ]

        values = dm14.read(
            dest_address=0xD4,
            direct=1,
            address=0x92000007,
            object_count=1,
            object_byte_size=4,
            return_raw_bytes=False,
            max_timeout=1.0,
        )

        assert values == [0xAABBCCDD]
        assert dm14.data_queue.empty()
    finally:
        fixture.stop()


def test_dm14_read_with_seed_key_exchange_step_driven():
    """Verify DM14 read with seed-key exchange in step-driven virtual time."""
    fixture = StepDrivenFixture(step_size=0.01)
    try:
        dm14 = j1939.Dm14Query(fixture.ca)
        dm14.set_seed_key_algorithm(lambda seed: seed ^ 0xFFFF)

        # 1. DM15 seed response: seed = 0xA55A (data[6]=0x5A, data[7]=0xA5)
        dm15_seed = [0x00, 0x11, 0xFF, 0xFF, 0xFF, 0xFF, 0x5A, 0xA5]
        # 2. DM15 proceed response
        dm15_proceed = [0x01, 0x11, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF]
        # 3. DM16 data frame
        dm16_data = [0x01, 0x42]
        # 4. DM15 complete response
        dm15_complete = [0x00, 0x19, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF]

        fixture.injected_responses = [
            (0x18D8F9D4, dm15_seed),
            (0x18D8F9D4, dm15_proceed),
            (0x1CD7F9D4, dm16_data),
            (0x18D8F9D4, dm15_complete),
        ]

        result = dm14.read(
            dest_address=0xD4,
            direct=1,
            address=0x92000007,
            object_count=1,
            return_raw_bytes=True,
            max_timeout=1.0,
        )

        assert result == bytearray([0x42])
        # Sent messages: 1. initial DM14 read, 2. DM14 key response, 3. DM14 complete
        assert len(fixture.sent_messages) == 3
        # Key message should have inverted seed: 0xA55A ^ 0xFFFF = 0x5AA5 -> [0xA5, 0x5A]
        key_msg_data = fixture.sent_messages[1][1]
        assert key_msg_data[6:8] == [0xA5, 0x5A]
    finally:
        fixture.stop()


# ---------------------------------------------------------------------------
# 3. Missing Reply Timeout in Virtual Time with No Wall-Clock Wait
# ---------------------------------------------------------------------------

def test_missing_reply_timeout_read_in_virtual_time():
    """dm14.read() times out in virtual time without wall-clock blocking when replies are absent."""
    fixture = StepDrivenFixture(step_size=0.01)
    try:
        dm14 = j1939.Dm14Query(fixture.ca)
        fixture.injected_responses = []  # No replies injected

        t0 = time.perf_counter()
        with pytest.raises(RuntimeError, match="No response from server"):
            dm14.read(
                dest_address=0xD4,
                direct=1,
                address=0x92000007,
                object_count=4,
                max_timeout=1.0,
            )
        elapsed_wall = time.perf_counter() - t0

        # Assert elapsed wall-clock time is < 0.1s
        assert (
            elapsed_wall < 0.1
        ), f"Read timeout blocked wall clock: took {elapsed_wall:.4f}s >= 0.1s"
        # Assert virtual time progressed to or past timeout
        assert fixture.sim_time >= 1.0, f"Virtual time did not advance: {fixture.sim_time} < 1.0"
    finally:
        fixture.stop()


def test_missing_reply_timeout_write_in_virtual_time():
    """dm14.write() times out in virtual time without wall-clock blocking when replies are absent."""
    fixture = StepDrivenFixture(step_size=0.01)
    try:
        dm14 = j1939.Dm14Query(fixture.ca)
        fixture.injected_responses = []  # No replies injected

        t0 = time.perf_counter()
        with pytest.raises(RuntimeError, match="No response from server"):
            dm14.write(
                dest_address=0xD4,
                direct=1,
                address=0x91000007,
                values=[0x11, 0x22, 0x33, 0x44],
                max_timeout=1.0,
            )
        elapsed_wall = time.perf_counter() - t0

        # Assert elapsed wall-clock time is < 0.1s
        assert (
            elapsed_wall < 0.1
        ), f"Write timeout blocked wall clock: took {elapsed_wall:.4f}s >= 0.1s"
        # Assert virtual time progressed to or past timeout
        assert fixture.sim_time >= 1.0, f"Virtual time did not advance: {fixture.sim_time} < 1.0"
    finally:
        fixture.stop()


# ---------------------------------------------------------------------------
# 4. DM15 Error Propagation & Clean Queue State
# ---------------------------------------------------------------------------

def test_dm15_error_propagation_busy_write():
    """DM15 busy error raises RuntimeError and leaves data_queue clean on write."""
    fixture = StepDrivenFixture(step_size=0.01)
    try:
        dm14 = j1939.Dm14Query(fixture.ca)

        # DM15 Busy error frame: status=OPERATION_FAILED(5), error=0x02 (Busy), edcp=0x07
        # Byte 1: 0x1B, Byte 2: 0x02 (Busy)
        dm15_busy = [0x00, 0x1B, 0x02, 0x00, 0x00, 0x07, 0xFF, 0xFF]
        fixture.injected_responses = [(0x18D8F9D4, dm15_busy)]

        with pytest.raises(RuntimeError, match="Busy"):
            dm14.write(
                dest_address=0xD4,
                direct=1,
                address=0x91000007,
                values=[0x11, 0x22],
                max_timeout=1.0,
            )

        # Verify data_queue is empty (sentinel None was drained and not left behind)
        assert dm14.data_queue.empty(), "data_queue leaked sentinel None or stale entry"
        assert dm14.exception_queue.empty()
    finally:
        fixture.stop()


def test_dm15_error_propagation_access_denied_read():
    """DM15 access denied error raises RuntimeError and leaves data_queue clean on read."""
    fixture = StepDrivenFixture(step_size=0.01)
    try:
        dm14 = j1939.Dm14Query(fixture.ca)

        # DM15 Security/access denied: error=0x1003 (Security: invalid key), edcp=0x07
        dm15_error = [0x00, 0x1B, 0x03, 0x10, 0x00, 0x07, 0xFF, 0xFF]
        fixture.injected_responses = [(0x18D8F9D4, dm15_error)]

        with pytest.raises(RuntimeError, match="Security: invalid key"):
            dm14.read(
                dest_address=0xD4,
                direct=1,
                address=0x92000007,
                object_count=2,
                max_timeout=1.0,
            )

        # Verify data_queue was popped before raising exception
        assert dm14.data_queue.empty(), "data_queue leaked sentinel None"
        assert dm14.exception_queue.empty()
    finally:
        fixture.stop()


def test_subsequent_operation_succeeds_after_error():
    """A subsequent operation succeeds after a previous error without queue pollution."""
    fixture = StepDrivenFixture(step_size=0.01)
    try:
        dm14 = j1939.Dm14Query(fixture.ca)

        # First operation: fails with busy error
        dm15_busy = [0x00, 0x1B, 0x02, 0x00, 0x00, 0x07, 0xFF, 0xFF]
        fixture.injected_responses = [(0x18D8F9D4, dm15_busy)]

        with pytest.raises(RuntimeError, match="Busy"):
            dm14.write(
                dest_address=0xD4,
                direct=1,
                address=0x91000007,
                values=[0x11],
                max_timeout=1.0,
            )

        assert dm14.data_queue.empty()
        assert dm14.exception_queue.empty()

        # Second operation: valid write that succeeds
        dm14.reset_query()
        dm15_proceed = [0x01, 0x11, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF]
        dm15_complete = [0x00, 0x19, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF]
        fixture.injected_responses = [
            (0x18D8F9D4, dm15_proceed),
            (0x18D8F9D4, dm15_complete),
        ]

        dm14.write(
            dest_address=0xD4,
            direct=1,
            address=0x91000007,
            values=[0x99],
            max_timeout=1.0,
        )

        assert dm14.data_queue.empty()
        assert dm14.exception_queue.empty()
    finally:
        fixture.stop()


# ---------------------------------------------------------------------------
# 5. MemoryAccess Step-Driven Synchronous Handling
# ---------------------------------------------------------------------------

def test_memory_access_threadless_synchronous_proceed():
    """MemoryAccess with start_threads=False has no background thread and services synchronously."""
    fixture = StepDrivenFixture(step_size=0.01)
    try:
        mem = j1939.MemoryAccess(fixture.ca, start_threads=False)
        assert mem._start_threads is False
        assert mem._job_thread is None

        # Track query received callback invocations
        received_callbacks = []

        def on_query_received():
            received_callbacks.append(fixture.sim_time)

        mem.set_notify(on_query_received)

        # Inject incoming DM14 read request sent from peer (SA=0xD4) to our ECU (DA=0xF9)
        # PGN DM14 (0xD900) -> CAN ID: 0x18D9F9D4
        dm14_rx = [0x01, 0x13, 0x03, 0x00, 0x00, 0x92, 0x07, 0x00]
        fixture.ecu.notify(0x18D9F9D4, bytearray(dm14_rx), fixture.sim_time)

        # Before service(): notify only queued the frame into dispatch_queue
        assert len(received_callbacks) == 0

        # Run one ECU service step:
        # Drains dispatch_queue -> notifies mem._listen_for_dm14 -> sets _proceed_event
        # -> iterates dependents -> invokes mem.service(sim_time) -> triggers on_query_received synchronously
        fixture.sim_time = 0.05
        fixture.ecu.service(fixture.sim_time)

        assert len(received_callbacks) == 1
        assert received_callbacks[0] == 0.05

        # Calling stop() cleans up cleanly
        mem.stop()
        assert mem._stopped is True

        # Idempotent stop
        mem.stop()
    finally:
        fixture.stop()


def test_memory_access_inherits_start_threads_false_from_parent_ecu():
    """MemoryAccess inherits start_threads=False when start_threads argument is omitted."""
    fixture = StepDrivenFixture(start_threads=False)
    try:
        mem = j1939.MemoryAccess(fixture.ca)
        assert mem._start_threads is False
        assert mem._job_thread is None
        mem.stop()
    finally:
        fixture.stop()


def test_memory_access_service_rejected_when_threads_running():
    """Calling service() on threaded MemoryAccess (start_threads=True) raises RuntimeError."""
    sent = []
    ecu = j1939.ElectronicControlUnit(
        send_message=lambda *a, **k: sent.append(a), start_threads=True
    )
    ca = AcceptAllCA(None, device_address_preferred=0xF9, bypass_address_claim=True)
    ecu.add_ca(controller_application=ca)

    mem = j1939.MemoryAccess(ca, start_threads=True)
    try:
        assert mem._job_thread is not None
        assert mem._job_thread.is_alive()
        with pytest.raises(
            RuntimeError,
            match="service\\(\\) cannot be invoked when background threads are running",
        ):
            mem.service()
    finally:
        mem.stop()
        ecu.stop()


def test_memory_access_safe_del_when_threadless():
    """MemoryAccess.__del__() handles threadless instances without errors."""
    fixture = StepDrivenFixture(start_threads=False)
    try:
        mem = j1939.MemoryAccess(fixture.ca, start_threads=False)
        assert mem._job_thread is None
        # Call __del__ explicitly to verify it handles threadless teardown safely
        mem.__del__()
        assert mem._stopped is True
    finally:
        fixture.stop()


# ---------------------------------------------------------------------------
# 6. ControllerApplication & ECU wait_until Provider Checks
# ---------------------------------------------------------------------------

def test_ca_wait_until_delegates_to_ecu():
    """ca.wait_until() delegates predicate and timeout to ECU's wait_until provider."""
    fixture = StepDrivenFixture(step_size=0.05)
    try:
        target_time = 0.20
        result = fixture.ca.wait_until(
            lambda: fixture.sim_time >= target_time, timeout=0.5
        )
        assert result is True
        assert fixture.sim_time >= target_time
    finally:
        fixture.stop()


def test_set_time_source_rebases_pending_timers():
    """set_time_source(rebase_timers=True) preserves remaining delay on new clock."""
    now = [100.0]
    new_now = [0.0]
    ecu = j1939.ElectronicControlUnit(
        send_message=lambda *_a, **_k: None,
        time_source=lambda: now[0],
        start_threads=False,
    )
    fired = []
    try:
        ecu.add_timer(0.5, lambda _cookie: fired.append(new_now[0]) or False)
        now[0] = 100.2

        ecu.set_time_source(lambda: new_now[0], rebase_timers=True)

        ecu.service(0.29)
        assert fired == []
        new_now[0] = 0.31
        ecu.service(0.31)
        assert fired == [0.31]
    finally:
        ecu.stop()


def test_ecu_set_wait_until_provider():
    """ecu.set_wait_until() updates custom wait_until provider dynamically."""
    custom_calls = []

    def custom_wait(predicate, timeout):
        custom_calls.append(timeout)
        return predicate()

    fixture = StepDrivenFixture(step_size=0.01)
    try:
        fixture.ecu.set_wait_until(custom_wait)
        condition = False
        res = fixture.ecu.wait_until(lambda: condition, 2.5)
        assert res is False
        assert custom_calls == [2.5]
    finally:
        fixture.stop()


# ---------------------------------------------------------------------------
# 7. Boundary, Edge-Case & Concurrency Regression Tests
# ---------------------------------------------------------------------------

def test_default_wait_until_immediate_true():
    """Default wall-clock wait_until returns True immediately (<10ms) without waiting for timeout."""
    ecu = j1939.ElectronicControlUnit(start_threads=False)
    t0 = time.monotonic()
    assert ecu.wait_until(lambda: True, 5.0) is True
    t1 = time.monotonic()
    assert (t1 - t0) < 0.01


def test_default_wait_until_delayed_true():
    """Default wall-clock wait_until polls and wakes up responsively when condition is met."""
    ecu = j1939.ElectronicControlUnit(start_threads=False)
    flag = False

    def setter():
        time.sleep(0.02)
        nonlocal flag
        flag = True

    th = threading.Thread(target=setter)
    th.start()
    t0 = time.monotonic()
    res = ecu.wait_until(lambda: flag, 0.5)
    t1 = time.monotonic()
    th.join()
    assert res is True
    assert 0.015 <= (t1 - t0) < 0.2


def test_default_wait_until_zero_and_negative_timeout():
    """Default wall-clock wait_until handles zero and negative timeouts properly."""
    ecu = j1939.ElectronicControlUnit(start_threads=False)
    # When condition is False, timeout <= 0 returns False immediately
    assert ecu.wait_until(lambda: False, 0) is False
    assert ecu.wait_until(lambda: False, -1.0) is False
    # When condition is True, timeout <= 0 returns True immediately
    assert ecu.wait_until(lambda: True, 0) is True
    assert ecu.wait_until(lambda: True, -0.5) is True


def test_default_wait_until_truthy_values():
    """Default wall-clock wait_until properly converts truthy/falsy non-bool return values to bool."""
    ecu = j1939.ElectronicControlUnit(start_threads=False)
    res = ecu.wait_until(lambda: [1, 2, 3], 0.1)
    assert res is True
    assert type(res) is bool

    res = ecu.wait_until(lambda: [], 0)
    assert res is False
    assert type(res) is bool


def test_default_wait_until_exception_propagation():
    """Default wall-clock wait_until propagates exceptions raised by predicate without swallowing."""
    ecu = j1939.ElectronicControlUnit(start_threads=False)

    class CustomPredicateError(Exception):
        pass

    def faulty():
        raise CustomPredicateError("test error")

    with pytest.raises(CustomPredicateError, match="test error"):
        ecu.wait_until(faulty, 1.0)


def test_wall_clock_dm14_timeout_when_wait_until_not_supplied():
    """When ECU runs with start_threads=True and no custom wait_until, DM14 operations use default wall-clock."""
    sent = []
    ecu = j1939.ElectronicControlUnit(
        send_message=lambda *a, **k: sent.append(a),
        start_threads=True,
    )
    ca = AcceptAllCA(None, device_address_preferred=0xF9, bypass_address_claim=True)
    ecu.add_ca(controller_application=ca)

    dm14 = j1939.Dm14Query(ca)
    try:
        t0 = time.monotonic()
        with pytest.raises(RuntimeError, match="No response from server"):
            dm14.write(
                dest_address=0xD4,
                direct=1,
                address=0x91000007,
                values=[0x01],
                max_timeout=0.08,
            )
        elapsed = time.monotonic() - t0
        assert 0.05 <= elapsed < 0.3
        assert dm14.data_queue.empty()
        assert dm14.exception_queue.empty()
    finally:
        ecu.stop()


def test_step_driven_zero_timeout_read_and_write():
    """Step-driven read and write raise RuntimeError immediately when max_timeout=0."""
    fixture = StepDrivenFixture(step_size=0.01)
    try:
        dm14 = j1939.Dm14Query(fixture.ca)

        with pytest.raises(RuntimeError, match="No response from server"):
            dm14.read(
                dest_address=0xD4,
                direct=1,
                address=0x92000007,
                object_count=1,
                max_timeout=0,
            )
        assert dm14.data_queue.empty()
        assert dm14.exception_queue.empty()

        dm14.reset_query()
        with pytest.raises(RuntimeError, match="No response from server"):
            dm14.write(
                dest_address=0xD4,
                direct=1,
                address=0x91000007,
                values=[0x42],
                max_timeout=0,
            )
        assert dm14.data_queue.empty()
        assert dm14.exception_queue.empty()
    finally:
        fixture.stop()


def test_step_driven_service_dependent_exception_isolation():
    """If a registered dependent's service() raises an exception, other dependents still run and ECU is unharmed."""
    ecu = j1939.ElectronicControlUnit(start_threads=False)

    class FailingDependent:
        def stop(self):
            pass

        def service(self, now):
            raise ArithmeticError("Faulty dependent computation")

    class HealthyDependent:
        def __init__(self):
            self.serviced_now = None

        def stop(self):
            pass

        def service(self, now):
            self.serviced_now = now

    failing = FailingDependent()
    healthy = HealthyDependent()

    ecu.register_dependent(failing)
    ecu.register_dependent(healthy)

    # Calling service should catch the ArithmeticError, log it, and continue to healthy dependent
    ecu.service(123.45)
    assert healthy.serviced_now == 123.45
    ecu.stop()


def test_step_driven_service_reentrant_call():
    """Reentrant ecu.service(now) call from within a dependent callback does not deadlock."""
    ecu = j1939.ElectronicControlUnit(start_threads=False)

    class ReentrantDependent:
        def __init__(self, ecu_instance):
            self.ecu = ecu_instance
            self.depth = 0
            self.max_depth = 0

        def stop(self):
            pass

        def service(self, now):
            self.depth += 1
            self.max_depth = max(self.max_depth, self.depth)
            if self.depth < 2:
                self.ecu.service(now + 0.01)
            self.depth -= 1

    reentrant_dep = ReentrantDependent(ecu)
    ecu.register_dependent(reentrant_dep)
    ecu.service(10.0)
    assert reentrant_dep.max_depth == 2
    assert reentrant_dep.depth == 0
    ecu.stop()


def test_step_driven_service_dependent_mutation_during_service():
    """Registering and unregistering dependents during service() executes safely outside lock."""
    ecu = j1939.ElectronicControlUnit(start_threads=False)

    class DynamicDependent:
        def __init__(self):
            self.serviced = False

        def stop(self):
            pass

        def service(self, now):
            self.serviced = True

    dynamic_dep = DynamicDependent()

    class MutatorDependent:
        def __init__(self, ecu_instance):
            self.ecu = ecu_instance
            self.count = 0

        def stop(self):
            pass

        def service(self, now):
            self.count += 1
            self.ecu.register_dependent(dynamic_dep)
            self.ecu.unregister_dependent(self)

    mutator = MutatorDependent(ecu)
    ecu.register_dependent(mutator)

    # Step 1: mutator runs, registers dynamic_dep, unregisters mutator
    ecu.service(1.0)
    assert mutator.count == 1
    assert dynamic_dep.serviced is False

    # Step 2: dynamic_dep is in dependents list, mutator is gone
    ecu.service(2.0)
    assert mutator.count == 1
    assert dynamic_dep.serviced is True
    ecu.stop()


def test_step_driven_service_type_error_in_dependent_not_retried(caplog):
    """Verify that a TypeError raised inside a dependent's service(now) is logged once and not retried with zero arguments."""
    ecu = j1939.ElectronicControlUnit(start_threads=False)

    class FailingDependent:
        def __init__(self):
            self.calls = []

        def stop(self):
            pass

        def service(self, *args, **kwargs):
            self.calls.append((args, kwargs))
            raise TypeError("Simulated internal type error")

    dep = FailingDependent()
    ecu.register_dependent(dep)

    with caplog.at_level(logging.ERROR):
        caplog.clear()
        ecu.service(10.0)

    # Dependent's service was called exactly once with positional argument 10.0
    assert dep.calls == [((10.0,), {})]

    # Exactly one error log captured in caplog
    error_records = [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert len(error_records) == 1
    assert "Error servicing dependent" in error_records[0].message
    assert error_records[0].exc_info is not None
    assert isinstance(error_records[0].exc_info[1], TypeError)
    assert "Simulated internal type error" in str(error_records[0].exc_info[1])

    ecu.stop()


def test_step_driven_ecu_service_with_threaded_memory_access_dependent(caplog):
    """Verify threaded MemoryAccess on step-driven ECU is not serviced during step, while direct service() raises."""
    fixture = StepDrivenFixture(step_size=0.01, start_threads=False)
    try:
        mem = j1939.MemoryAccess(fixture.ca, start_threads=True)
        try:
            assert mem.is_threaded is True
            assert mem._job_thread is not None and mem._job_thread.is_alive()

            # Calling mem.service() directly raises RuntimeError
            with pytest.raises(
                RuntimeError,
                match=r"service\(\) cannot be invoked when background threads are running",
            ):
                mem.service()

            # Under caplog.at_level(logging.ERROR), call ecu.service(1.0) and ecu.service(2.0)
            with caplog.at_level(logging.ERROR):
                caplog.clear()
                fixture.ecu.service(1.0)
                fixture.ecu.service(2.0)

            # Assert no error records logged in caplog, no exceptions raised
            error_records = [r for r in caplog.records if r.levelno >= logging.ERROR]
            assert error_records == []
        finally:
            mem.stop()
    finally:
        fixture.stop()


def test_step_driven_service_zero_argument_contract_not_retried(caplog):
    """Verify that a zero-arg service() method is not retried when called with service(now)."""
    ecu = j1939.ElectronicControlUnit(start_threads=False)

    class ZeroArgDependent:
        def __init__(self):
            self.invocations = 0

        def stop(self):
            pass

        def service(self):
            self.invocations += 1

    dep = ZeroArgDependent()
    ecu.register_dependent(dep)

    with caplog.at_level(logging.ERROR):
        caplog.clear()
        ecu.service(5.0)

    # Invocations must remain 0 because 0-arg retry was removed
    assert dep.invocations == 0

    error_records = [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert len(error_records) == 1
    assert "Error servicing dependent" in error_records[0].message
    assert error_records[0].exc_info is not None
    assert isinstance(error_records[0].exc_info[1], TypeError)

    ecu.stop()


def test_dm14_query_read_and_write_invoke_ca_wait_until():
    """Verify that Dm14Query.read() and write() invoke self._ca.wait_until."""
    fixture = StepDrivenFixture(step_size=0.01)
    try:
        dm14 = j1939.Dm14Query(fixture.ca)
        ca_wait_until_calls = []
        orig_ca_wait_until = fixture.ca.wait_until

        def spy_ca_wait_until(predicate, timeout):
            ca_wait_until_calls.append(timeout)
            return orig_ca_wait_until(predicate, timeout)

        fixture.ca.wait_until = spy_ca_wait_until

        # 1. Read timeout invokes ca.wait_until
        with pytest.raises(RuntimeError, match="No response from server"):
            dm14.read(
                dest_address=0xD4,
                direct=1,
                address=0x92000007,
                object_count=1,
                max_timeout=0.05,
            )
        assert len(ca_wait_until_calls) == 1
        assert ca_wait_until_calls[0] == 0.05

        ca_wait_until_calls.clear()

        # 2. Write timeout invokes ca.wait_until
        dm14.reset_query()
        with pytest.raises(RuntimeError, match="No response from server"):
            dm14.write(
                dest_address=0xD4,
                direct=1,
                address=0x91000007,
                values=[0x55],
                max_timeout=0.05,
            )
        assert len(ca_wait_until_calls) == 1
        assert ca_wait_until_calls[0] == 0.05
    finally:
        fixture.stop()



