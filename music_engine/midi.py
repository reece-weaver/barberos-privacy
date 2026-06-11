"""Zero-dependency Standard MIDI File (SMF) reader and writer.

Supports format 0/1 files, note on/off, tempo and time-signature meta events,
and program changes — everything the analyzer and skeleton exporter need.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field


@dataclass
class NoteEvent:
    start: float        # in beats (quarter notes)
    duration: float     # in beats
    pitch: int          # MIDI note number
    velocity: int
    channel: int = 0
    track: int = 0


@dataclass
class MidiSong:
    notes: list[NoteEvent] = field(default_factory=list)
    tempo_bpm: float = 120.0
    time_signature: tuple[int, int] = (4, 4)
    ticks_per_beat: int = 480

    @property
    def length_beats(self) -> float:
        return max((n.start + n.duration for n in self.notes), default=0.0)


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------

def _read_varlen(data: bytes, pos: int) -> tuple[int, int]:
    value = 0
    while True:
        byte = data[pos]
        pos += 1
        value = (value << 7) | (byte & 0x7F)
        if not byte & 0x80:
            return value, pos


def read_midi(path: str) -> MidiSong:
    with open(path, "rb") as fh:
        data = fh.read()
    if data[:4] != b"MThd":
        raise ValueError(f"{path} is not a Standard MIDI File")
    header_len, fmt, ntracks, division = struct.unpack(">IHHH", data[4:14])
    if division & 0x8000:
        raise ValueError("SMPTE time division is not supported")
    song = MidiSong(ticks_per_beat=division or 480)
    pos = 8 + header_len
    tempo_set = False

    for track_index in range(ntracks):
        if data[pos:pos + 4] != b"MTrk":
            break
        track_len = struct.unpack(">I", data[pos + 4:pos + 8])[0]
        tpos, end = pos + 8, pos + 8 + track_len
        pos = end
        tick = 0
        running_status = 0
        open_notes: dict[tuple[int, int], tuple[int, int]] = {}  # (ch, pitch) -> (tick, vel)

        while tpos < end:
            delta, tpos = _read_varlen(data, tpos)
            tick += delta
            status = data[tpos]
            if status & 0x80:
                tpos += 1
                if status < 0xF0:
                    running_status = status
            else:
                status = running_status

            kind = status & 0xF0
            channel = status & 0x0F
            if kind == 0x90 or kind == 0x80:  # note on / off
                pitch, vel = data[tpos], data[tpos + 1]
                tpos += 2
                key = (channel, pitch)
                if kind == 0x90 and vel > 0:
                    open_notes.setdefault(key, (tick, vel))
                elif key in open_notes:
                    start_tick, on_vel = open_notes.pop(key)
                    song.notes.append(NoteEvent(
                        start=start_tick / song.ticks_per_beat,
                        duration=max(tick - start_tick, 1) / song.ticks_per_beat,
                        pitch=pitch, velocity=on_vel, channel=channel, track=track_index,
                    ))
            elif kind in (0xA0, 0xB0, 0xE0):  # aftertouch, CC, pitch bend
                tpos += 2
            elif kind in (0xC0, 0xD0):  # program change, channel pressure
                tpos += 1
            elif status == 0xFF:  # meta
                meta_type = data[tpos]
                length, tpos = _read_varlen(data, tpos + 1)
                payload = data[tpos:tpos + length]
                tpos += length
                if meta_type == 0x51 and not tempo_set:
                    usec = int.from_bytes(payload, "big")
                    if usec:
                        song.tempo_bpm = 60_000_000 / usec
                        tempo_set = True
                elif meta_type == 0x58 and length >= 2:
                    song.time_signature = (payload[0], 2 ** payload[1])
            elif status in (0xF0, 0xF7):  # sysex
                length, tpos = _read_varlen(data, tpos)
                tpos += length
            else:
                tpos += 1
    song.notes.sort(key=lambda n: (n.start, n.pitch))
    return song


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------

def _varlen(value: int) -> bytes:
    chunks = [value & 0x7F]
    value >>= 7
    while value:
        chunks.append((value & 0x7F) | 0x80)
        value >>= 7
    return bytes(reversed(chunks))


def write_midi(path: str, tracks: list[list[NoteEvent]], tempo_bpm: float,
               time_signature: tuple[int, int] = (4, 4),
               programs: list[int] | None = None,
               track_names: list[str] | None = None,
               ticks_per_beat: int = 480) -> None:
    """Write a format-1 SMF. Each entry in `tracks` becomes one MTrk chunk."""
    chunks = []

    # Conductor track: tempo + time signature.
    conductor = bytearray()
    conductor += _varlen(0) + b"\xff\x51\x03" + int(60_000_000 / tempo_bpm).to_bytes(3, "big")
    denom_pow = max(0, (time_signature[1]).bit_length() - 1)
    conductor += _varlen(0) + b"\xff\x58\x04" + bytes([time_signature[0], denom_pow, 24, 8])
    conductor += _varlen(0) + b"\xff\x2f\x00"
    chunks.append(bytes(conductor))

    for ti, notes in enumerate(tracks):
        events: list[tuple[int, int, bytes]] = []  # (tick, order, payload)
        channel = notes[0].channel if notes else ti
        body = bytearray()
        if track_names and ti < len(track_names):
            name = track_names[ti].encode()
            body += _varlen(0) + b"\xff\x03" + _varlen(len(name)) + name
        if programs and ti < len(programs) and channel != 9:
            body += _varlen(0) + bytes([0xC0 | channel, programs[ti]])
        for n in notes:
            on_tick = round(n.start * ticks_per_beat)
            off_tick = round((n.start + n.duration) * ticks_per_beat)
            vel = max(1, min(127, n.velocity))
            events.append((on_tick, 1, bytes([0x90 | n.channel, n.pitch, vel])))
            events.append((max(off_tick, on_tick + 1), 0, bytes([0x80 | n.channel, n.pitch, 0])))
        events.sort(key=lambda e: (e[0], e[1]))
        tick = 0
        for etick, _, payload in events:
            body += _varlen(etick - tick) + payload
            tick = etick
        body += _varlen(0) + b"\xff\x2f\x00"
        chunks.append(bytes(body))

    with open(path, "wb") as fh:
        fh.write(b"MThd" + struct.pack(">IHHH", 6, 1, len(chunks), ticks_per_beat))
        for chunk in chunks:
            fh.write(b"MTrk" + struct.pack(">I", len(chunk)) + chunk)
