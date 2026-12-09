"""Diagnose what the board is actually sending on a CDC port.

FFT.py only reports "No META packet received within Ns" -- it can't tell you
*why*. This opens the port, listens, and reports exactly what arrived, so you
can tell these apart:

  * nothing at all            -> firmware not transmitting / not enumerated
  * bytes but no magic words  -> wrong port (e.g. the ST-Link VCP's ASCII), or
                                 a protocol mismatch
  * DATA but no META          -> the META packet is being dropped
  * CRC failures              -> framing or CRC mismatch between the two sides

Usage:
    python Tools/serial_probe.py                 # auto-pick the STM32 CDC port
    python Tools/serial_probe.py COM18 --seconds 5
"""
import argparse
import collections
import os
import struct
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "FFT_Visualize"))

try:
    import serial
    import serial.tools.list_ports as list_ports
except ImportError:
    sys.exit("needs pyserial:  pip install pyserial")

from protocol import MAGIC_DATA, MAGIC_DATA2, MAGIC_META, crc16_ccitt

# ST's default descriptor for an STM32 device-mode CDC. The ST-Link's own VCP
# is a different PID (0x374B / 0x374E / 0x374F / 0x3752) -- picking the wrong
# one of the two is the single most common cause of "no META".
STM32_CDC_VIDPID = (0x0483, 0x5740)
STLINK_VCP_PIDS = {0x374B, 0x374E, 0x374F, 0x3752}


def pick_port():
    cdc, stlink = [], []
    for p in list_ports.comports():
        if p.vid is None:
            continue
        if (p.vid, p.pid) == STM32_CDC_VIDPID:
            cdc.append(p)
        elif p.vid == 0x0483 and p.pid in STLINK_VCP_PIDS:
            stlink.append(p)
    for p in stlink:
        print(f"  note: {p.device} is the ST-Link VCP (debug text only, not the sample stream)")
    if not cdc:
        sys.exit("No STM32 CDC port (0483:5740) found. Is the target USB cable "
                 "connected to PA11/PA12?")
    if len(cdc) > 1:
        sys.exit("Multiple STM32 CDC ports found; pass one explicitly: "
                 + ", ".join(p.device for p in cdc))
    return cdc[0].device


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("port", nargs="?", help="e.g. COM18 (default: auto-detect)")
    ap.add_argument("--seconds", type=float, default=5.0)
    args = ap.parse_args()

    port = args.port or pick_port()
    print(f"Listening on {port} for {args.seconds:.0f}s ...\n")

    stats = collections.Counter()
    buf = bytearray()
    first_bytes = b""
    rates, counts = set(), set()

    with serial.Serial(port, 115200, timeout=0.2) as ser:
        deadline = time.time() + args.seconds
        while time.time() < deadline:
            chunk = ser.read(4096)
            if not chunk:
                continue
            stats["bytes"] += len(chunk)
            if not first_bytes:
                first_bytes = bytes(chunk[:32])
            buf.extend(chunk)

            # Same framing logic as protocol.py, but counting instead of decoding.
            while True:
                idxs = [i for i in (buf.find(MAGIC_META), buf.find(MAGIC_DATA),
                                    buf.find(MAGIC_DATA2)) if i != -1]
                if not idxs:
                    stats["junk_bytes"] += max(0, len(buf) - 3)
                    del buf[: max(0, len(buf) - 3)]
                    break
                idx = min(idxs)
                if idx:
                    stats["junk_bytes"] += idx
                    del buf[:idx]
                if buf.startswith(MAGIC_DATA2):
                    if len(buf) < 6:
                        break
                    (n,) = struct.unpack_from("<H", buf, 4)
                    need = 8 + n * 4          # two channels
                    if len(buf) < need:
                        break
                    payload = bytes(buf[4 : 6 + n * 4])
                    (crc_rx,) = struct.unpack_from("<H", buf, 6 + n * 4)
                    if crc16_ccitt(payload) == crc_rx:
                        stats["data_ok"] += 1
                        stats["samples"] += n
                        counts.add(n)
                        stats["dual_channel"] = 1
                    else:
                        stats["data_badcrc"] += 1
                    del buf[:need]
                elif buf.startswith(MAGIC_META):
                    if len(buf) < 14:
                        break
                    payload = bytes(buf[4:12])
                    (crc_rx,) = struct.unpack_from("<H", buf, 12)
                    if crc16_ccitt(payload) == crc_rx:
                        rate, _temp = struct.unpack_from("<If", payload, 0)
                        rates.add(rate)
                        stats["meta_ok"] += 1
                    else:
                        stats["meta_badcrc"] += 1
                    del buf[:14]
                else:
                    if len(buf) < 6:
                        break
                    (n,) = struct.unpack_from("<H", buf, 4)
                    need = 8 + n * 2
                    if len(buf) < need:
                        break
                    payload = bytes(buf[4 : 6 + n * 2])
                    (crc_rx,) = struct.unpack_from("<H", buf, 6 + n * 2)
                    if crc16_ccitt(payload) == crc_rx:
                        stats["data_ok"] += 1
                        stats["samples"] += n
                        counts.add(n)
                    else:
                        stats["data_badcrc"] += 1
                    del buf[:need]

    secs = args.seconds
    print(f"bytes received : {stats['bytes']}  ({stats['bytes']/secs/1000:.1f} kB/s)")
    print(f"META ok        : {stats['meta_ok']}   bad CRC: {stats['meta_badcrc']}")
    print(f"DATA ok        : {stats['data_ok']}   bad CRC: {stats['data_badcrc']}")
    chans = 2 if stats["dual_channel"] else 1
    print(f"channels       : {chans}" + ("  (DAT2: ch0=ADS8681, ch1=STM32 ADC)" if chans == 2 else "  (DATA)"))
    print(f"samples        : {stats['samples']}  ({stats['samples']/secs/1000:.1f} kSPS observed, per channel)")
    print(f"unframed bytes : {stats['junk_bytes']}")
    if rates:
        print(f"META sample_rate: {sorted(rates)}")
    if counts:
        print(f"DATA samples/pkt: {sorted(counts)}")
    if first_bytes:
        printable = "".join(chr(b) if 32 <= b < 127 else "." for b in first_bytes)
        print(f"first bytes    : {first_bytes.hex(' ')}\n                 |{printable}|")

    print("\n-> ", end="")
    if not stats["bytes"]:
        print("NOTHING RECEIVED. Firmware not transmitting, or this port isn't the\n"
              "   target's CDC. Check the board is running (LD2 lit) and reflashed.")
    elif stats["meta_ok"] and stats["data_ok"]:
        print("Stream is healthy. FFT.py should work on this port.")
    elif stats["data_ok"] and not stats["meta_ok"]:
        print("DATA arrives but META does not -- META is being dropped.\n"
              "   Reflash: FFT_Stream_Poll() must retry META until USB accepts it.")
    elif stats["meta_badcrc"] or stats["data_badcrc"]:
        print("Packets found but CRC fails -- firmware/host CRC or framing mismatch.")
    else:
        print("Bytes arrive but no valid packets. If the dump above looks like ASCII,\n"
              "   this is the ST-Link VCP (debug text), not the sample stream.")


if __name__ == "__main__":
    main()
