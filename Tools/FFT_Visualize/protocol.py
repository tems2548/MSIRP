"""Wire protocol for the ESP32 <-> FFT.py serial link: CRC-16/CCITT framing
and the background SerialReader thread that decodes it into voltage
samples. Mirrors main.c's packet format bit-for-bit (see crc16_ccitt's
docstring).
"""
import queue
import struct
import threading
import time

try:
    import serial
except ImportError:
    serial = None


# How long without a single decoded packet before the link is treated as dead.
# The firmware re-sends META once per second even when idle, so anything past
# a few seconds means the board stopped, was unplugged, or reset.
STALL_TIMEOUT_S = 3.0

# Hard ceiling on how many samples may sit unread in a channel queue.
#
# The queues used to be unbounded, and the display drains them completely every
# frame -- so a backlog made each frame slower, which let the backlog grow, and
# the UI locked up. Measured on the display path: 3,300 queued samples cost
# 8 ms a frame, 200,000 cost 370 ms, 900,000 cost 1,756 ms.
#
# Only the newest `window size` samples can ever be shown, so anything past
# this bound is data the display could never have drawn. Dropping it is what
# keeps a stall from compounding; the count is surfaced so it is never silent.
MAX_QUEUED_SAMPLES = 60000


MAGIC_META = b"META"
MAGIC_DATA = b"DATA"
MAGIC_DATA2 = b"DAT2"   # dual-channel: ch0 = ADS8681, ch1 = STM32 internal ADC

# Host -> device. The stream is otherwise one-way; this is the only frame the
# host sends. See Core/Src/fft_cmd.c for the decoder.
MAGIC_CMD = b"CMD!"
CMD_SET_RATE = 0x01
CMD_PING = 0x02
CMD_MAX_PAYLOAD = 8      # must match CMD_MAX_PAYLOAD in fft_cmd.c

# Rates offered by the UI. Every one divides the 96 MHz timer clock exactly,
# so the board achieves them with no rounding error -- but it still reports
# the achieved rate in META and that is what the host must believe.
#
# The board clamps to [1 kHz, 250 kHz]; the ceiling is USB, not the ADS8681
# (a 1 MSPS part). Rates above SAFE_RATE_MAX_HZ work but run close enough to
# the one-packet-per-USB-frame limit that dropped samples become likely, so
# the UI marks them rather than hiding them.
SAMPLE_RATES_HZ = (8000, 16000, 32000, 48000, 96000, 100000, 125000, 200000, 250000)
SAFE_RATE_MAX_HZ = 125000


def trim_queue(q, keep):
    """Drop the oldest entries so at most `keep` remain. Returns how many went.

    Operates on the deque under the queue's own lock rather than calling
    get_nowait() in a loop. That is not a micro-optimisation: draining 900,000
    items one at a time measured 816 ms -- long enough on its own to freeze the
    window it is supposed to be protecting -- against 3 ms for a bulk clear.
    """
    with q.mutex:
        excess = len(q.queue) - keep
        if excess <= 0:
            return 0
        for _ in range(excess):
            q.queue.popleft()
        q.not_full.notify_all()
        return excess


def clear_queue(q):
    """Empty a queue in one operation. Returns how many entries were dropped."""
    with q.mutex:
        n = len(q.queue)
        q.queue.clear()
        q.unfinished_tasks = 0
        q.not_full.notify_all()
        return n


def crc16_ccitt(data, crc=0xFFFF):
    """CRC-16/CCITT-FALSE (poly 0x1021, init 0xFFFF). Must match main.c's
    crc16_ccitt_update() bit-for-bit -- verified against the standard test
    vector (CRC of b"123456789" == 0x29B1) when this was written."""
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ 0x1021) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
    return crc


class SerialReader:
    """Reads main.c's framed ADC stream off a serial port in a background
    thread and feeds decoded voltage samples into a queue.

    Packets are framed with an ASCII magic word (META/DATA) so the parser
    can resync past any ESP_LOG text that lands in the same UART stream.
    """

    def __init__(self, port, baud):
        if serial is None:
            raise RuntimeError("--serial requires pyserial: pip install pyserial")
        self.ser = serial.Serial(port, baud, timeout=0.5)
        self.port = port
        self.baud = baud
        # One queue per acquisition channel. ch1 stays empty for single-channel
        # (DATA) streams; self.channels says which the board is actually sending.
        self.sample_queue = queue.Queue()
        self.sample_queue_ch1 = queue.Queue()
        self.channels = 1
        self.sample_rate = None
        self.temp_c = None  # die temperature; NaN if the board has no working sensor
        self.packets_ok = 0
        self.packets_bad = 0
        # Samples discarded because the host fell behind (see
        # MAX_QUEUED_SAMPLES). Distinct from packets_bad, which is a link
        # problem -- this one means the display could not keep up.
        self.dropped_backlog = 0
        # Link health, polled by the UI so it can offer a reconnect. Set to
        # False (with error text) the moment the read loop fails -- previously
        # an unplugged board just killed this thread silently and the display
        # froze with no indication of why.
        self.connected = True
        self.error = None
        self.last_packet_time = time.monotonic()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _trim_backlog(self):
        """Drop the oldest samples once a queue exceeds MAX_QUEUED_SAMPLES.

        Called once per decoded packet, not per sample: a packet carries
        hundreds of samples, so the qsize() check is free by comparison.
        Oldest-first, because the display shows the newest window and stale
        samples are exactly the ones it would have discarded anyway.
        """
        for q in (self.sample_queue, self.sample_queue_ch1):
            self.dropped_backlog += trim_queue(q, MAX_QUEUED_SAMPLES)

    def send_command(self, cmd, payload=b""):
        """Send one command frame to the board over the same CDC pipe.

        Frame mirrors fft_cmd.c: MAGIC_CMD + cmd + len + payload + CRC-16,
        with the CRC covering everything after the magic word -- the same
        convention the inbound META/DATA packets use.

        Returns True if the bytes were handed to the driver. That is NOT
        confirmation the board acted on them: the reply arrives as a fresh
        META in the sample stream, so callers that care must watch for it
        (see wait_for_rate_change).
        """
        if len(payload) > CMD_MAX_PAYLOAD:
            raise ValueError(f"payload {len(payload)}B exceeds the firmware cap of {CMD_MAX_PAYLOAD}B")
        body = bytes([cmd, len(payload)]) + payload
        frame = MAGIC_CMD + body + struct.pack("<H", crc16_ccitt(body))
        try:
            self.ser.write(frame)
            self.ser.flush()
            return True
        except Exception as exc:
            # Same failure modes as the read path (unplugged, port stolen).
            # Record it so the UI reports a reason instead of a dead control.
            self.error = f"command write failed: {exc}"
            self.connected = False
            return False

    def set_sample_rate(self, rate_hz):
        """Ask the board to retune its sample clock.

        The board clamps and rounds to what its 16-bit timer can produce, so
        the achieved rate is usually NOT the requested one; it is announced in
        the META that follows. Callers should treat self.sample_rate after the
        next META as the truth.
        """
        return self.send_command(CMD_SET_RATE, struct.pack("<I", int(rate_hz)))

    def ping(self):
        """Ask for an immediate META. Proves the command path end-to-end
        without changing any setting."""
        return self.send_command(CMD_PING)

    def wait_for_rate_change(self, previous_rate, timeout=2.0):
        """Block until META reports a rate different from previous_rate.

        Returns the new rate, or None on timeout. Used after set_sample_rate()
        so the UI rebuilds its frequency axis from the rate the board actually
        achieved rather than the one that was asked for.
        """
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.sample_rate is not None and self.sample_rate != previous_rate:
                return self.sample_rate
            time.sleep(0.01)
        return None

    def is_stalled(self):
        """True if the port is still open but no packet has decoded recently."""
        return (time.monotonic() - self.last_packet_time) > STALL_TIMEOUT_S

    def is_healthy(self):
        return self.connected and not self.is_stalled()

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=1)
        try:
            self.ser.close()
        except Exception:
            pass  # already gone (e.g. unplugged) -- nothing to salvage

    def _run(self):
        buf = bytearray()
        while not self._stop.is_set():
            try:
                chunk = self.ser.read(4096)
            except Exception as exc:
                # Unplugged mid-stream, driver removed, port stolen, etc.
                # Record it so the UI can say what happened and offer to
                # reconnect, rather than just freezing.
                self.error = str(exc)
                self.connected = False
                return
            if chunk:
                buf.extend(chunk)
                self._parse(buf)

    def _parse(self, buf):
        """Consumes complete packets from buf in place, leaving any
        trailing partial packet for the next read."""
        while True:
            idx_meta = buf.find(MAGIC_META)
            idx_data = buf.find(MAGIC_DATA)
            idx_data2 = buf.find(MAGIC_DATA2)
            candidates = [i for i in (idx_meta, idx_data, idx_data2) if i != -1]
            if not candidates:
                # Keep a short tail in case a magic word is split across reads.
                del buf[: max(0, len(buf) - 3)]
                return
            idx = min(candidates)
            if idx > 0:
                del buf[:idx]

            if buf.startswith(MAGIC_DATA2):
                if len(buf) < 6:
                    return
                (count,) = struct.unpack_from("<H", buf, 4)
                # magic(4) + count(2) + ch0(2*count) + ch1(2*count) + crc(2)
                needed = 8 + count * 4
                if len(buf) < needed:
                    return
                payload = bytes(buf[4 : 6 + count * 4])   # count field + both blocks
                (crc_received,) = struct.unpack_from("<H", buf, 6 + count * 4)
                if crc16_ccitt(payload) == crc_received:
                    both = struct.unpack_from(f"<{count * 2}h", payload, 2)
                    for mv in both[:count]:
                        self.sample_queue.put(mv / 1000.0)
                    for mv in both[count:]:
                        self.sample_queue_ch1.put(mv / 1000.0)
                    self.channels = 2
                    self._trim_backlog()
                    self.packets_ok += 1
                    self.last_packet_time = time.monotonic()
                else:
                    self.packets_bad += 1
                del buf[:needed]
            elif buf.startswith(MAGIC_META):
                if len(buf) < 14:
                    return
                payload = bytes(buf[4:12])  # rate(4) + temp_c float32(4)
                (crc_received,) = struct.unpack_from("<H", buf, 12)
                if crc16_ccitt(payload) == crc_received:
                    self.sample_rate, self.temp_c = struct.unpack_from("<If", payload, 0)
                    self.packets_ok += 1
                    self.last_packet_time = time.monotonic()
                else:
                    self.packets_bad += 1
                del buf[:14]
            else:  # MAGIC_DATA
                if len(buf) < 6:
                    return
                (count,) = struct.unpack_from("<H", buf, 4)
                needed = 8 + count * 2  # magic(4) + count(2) + samples + crc(2)
                if len(buf) < needed:
                    return
                payload = bytes(buf[4 : 6 + count * 2])  # count field + samples
                (crc_received,) = struct.unpack_from("<H", buf, 6 + count * 2)
                if crc16_ccitt(payload) == crc_received:
                    samples_mv = struct.unpack_from(f"<{count}h", payload, 2)
                    for mv in samples_mv:
                        self.sample_queue.put(mv / 1000.0)  # convert mV to V
                    self._trim_backlog()
                    self.packets_ok += 1
                    self.last_packet_time = time.monotonic()
                else:
                    self.packets_bad += 1
                del buf[:needed]


CONNECT_TIMEOUT_S = 6.0  # ESP32 reboots on port-open + runs a 1s rate
                          # measurement before its first META packet.
