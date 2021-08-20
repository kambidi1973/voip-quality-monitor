"""
RTCP Analyzer - Real-time Transport Control Protocol Parser
============================================================

Parses RTCP Sender Reports (SR), Receiver Reports (RR), and Extended
Reports (XR) to extract voice quality metrics from RTP media streams.

RTCP is defined in RFC 3550 and provides feedback on the quality of
RTP media delivery. For VoIP quality monitoring, the key RTCP packet
types are:

    - SR (Sender Report, PT=200): Sent by RTP senders, contains NTP
      timestamp, RTP timestamp, packet/octet counts, plus receiver
      report blocks for streams being received.

    - RR (Receiver Report, PT=201): Sent by receivers, contains
      fraction lost, cumulative packets lost, highest sequence number,
      interarrival jitter, and timestamps for RTT computation.

    - XR (Extended Report, PT=207): Defined in RFC 3611, provides
      VoIP-specific metrics including MOS scores, jitter buffer stats,
      burst/gap loss metrics, and signal/noise levels.

References:
    - RFC 3550 - RTP: A Transport Protocol for Real-Time Applications
    - RFC 3611 - RTP Control Protocol Extended Reports (RTCP XR)
    - RFC 6035 - Session Initiation Protocol Event Package for SRQM

Author: Gopala Rao Kambidi
"""

from __future__ import annotations

import struct
import time
import logging
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Optional

logger = logging.getLogger(__name__)


class RTCPPacketType(IntEnum):
    """RTCP packet type identifiers per RFC 3550."""
    SR = 200   # Sender Report
    RR = 201   # Receiver Report
    SDES = 202  # Source Description
    BYE = 203  # Goodbye
    APP = 204  # Application-defined
    XR = 207   # Extended Report (RFC 3611)


class XRBlockType(IntEnum):
    """RTCP XR block type identifiers per RFC 3611."""
    LOSS_RLE = 1          # Loss RLE Report Block
    DUPLICATE_RLE = 2     # Duplicate RLE Report Block
    PACKET_RECEIPT = 3    # Packet Receipt Times Report Block
    RECEIVER_REF = 4      # Receiver Reference Time Report Block
    DLRR = 5              # DLRR Report Block
    STATS_SUMMARY = 6     # Statistics Summary Report Block
    VOIP_METRICS = 7      # VoIP Metrics Report Block


@dataclass
class RTCPHeader:
    """RTCP common header (4 bytes).

    Format (RFC 3550 Section 6.4.1):
        0                   1                   2                   3
        0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1
       +-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
       |V=2|P|    RC   |   PT          |             length            |
       +-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
    """
    version: int
    padding: bool
    reception_count: int  # RC field: count of report blocks
    packet_type: int
    length_words: int  # Length in 32-bit words minus one

    @property
    def length_bytes(self) -> int:
        """Total packet length in bytes."""
        return (self.length_words + 1) * 4


@dataclass
class ReceiverReportBlock:
    """RTCP Receiver Report block per RFC 3550 Section 6.4.1.

    Each report block carries quality statistics for a single synchronization
    source (SSRC) being received.
    """
    ssrc: int                    # SSRC of the source being reported
    fraction_lost: float         # Fraction of packets lost since last RR (0.0-1.0)
    cumulative_lost: int         # Total packets lost since start
    highest_seq_num: int         # Extended highest sequence number received
    interarrival_jitter: int     # Interarrival jitter (timestamp units)
    last_sr_timestamp: int       # Last SR NTP timestamp (middle 32 bits)
    delay_since_last_sr: int     # Delay since last SR (1/65536 seconds)

    @property
    def fraction_lost_pct(self) -> float:
        """Fraction lost as percentage."""
        return self.fraction_lost * 100.0

    @property
    def jitter_ms(self) -> float:
        """Interarrival jitter in milliseconds (assuming 8kHz clock)."""
        return self.interarrival_jitter / 8.0

    @property
    def delay_since_last_sr_ms(self) -> float:
        """Delay since last SR in milliseconds."""
        return self.delay_since_last_sr * 1000.0 / 65536.0


@dataclass
class SenderInfo:
    """RTCP Sender Report sender info per RFC 3550 Section 6.4.1."""
    ntp_timestamp_msw: int    # NTP timestamp most significant word
    ntp_timestamp_lsw: int    # NTP timestamp least significant word
    rtp_timestamp: int        # RTP timestamp
    sender_packet_count: int  # Sender's packet count
    sender_octet_count: int   # Sender's octet count

    @property
    def ntp_timestamp(self) -> float:
        """NTP timestamp as float (seconds since 1900-01-01)."""
        return self.ntp_timestamp_msw + self.ntp_timestamp_lsw / (2**32)

    @property
    def unix_timestamp(self) -> float:
        """Convert NTP timestamp to Unix epoch."""
        # NTP epoch is 1900-01-01, Unix is 1970-01-01
        ntp_unix_delta = 2208988800
        return self.ntp_timestamp - ntp_unix_delta


@dataclass
class VoIPMetricsBlock:
    """RTCP XR VoIP Metrics Report Block per RFC 3611 Section 4.7.

    This block type provides comprehensive VoIP quality metrics including
    loss, discard, burst/gap statistics, delay, signal levels, and
    quality estimates.
    """
    ssrc: int
    loss_rate: int           # Fraction of RTP packets lost (0-255 = 0-100%)
    discard_rate: int        # Fraction discarded by jitter buffer (0-255)
    burst_density: int       # Fraction of loss/discard in burst periods
    gap_density: int         # Fraction of loss/discard in gap periods
    burst_duration: int      # Mean burst duration in ms
    gap_duration: int        # Mean gap duration in ms
    round_trip_delay: int    # Most recent RTT in ms
    end_system_delay: int    # End system delay in ms
    signal_level: int        # Voice signal level (dBm0, signed)
    noise_level: int         # Noise level (dBm0, signed)
    rerl: int               # Residual Echo Return Loss (dB)
    gmin: int               # Gap threshold
    r_factor: int           # R-factor (voice quality, 0-100 or 127=unavail)
    ext_r_factor: int       # External R-factor
    mos_lq: int             # MOS-LQ (1-5 scaled by 10, or 127=unavail)
    mos_cq: int             # MOS-CQ (1-5 scaled by 10, or 127=unavail)
    rx_config: int          # Receiver configuration byte
    jitter_buffer_nominal: int   # Nominal jitter buffer size (ms)
    jitter_buffer_maximum: int   # Maximum jitter buffer size (ms)
    jitter_buffer_abs_max: int   # Absolute maximum jitter buffer size (ms)

    @property
    def loss_rate_pct(self) -> float:
        """Loss rate as percentage."""
        return self.loss_rate * 100.0 / 256.0

    @property
    def discard_rate_pct(self) -> float:
        """Discard rate as percentage."""
        return self.discard_rate * 100.0 / 256.0

    @property
    def mos_lq_score(self) -> Optional[float]:
        """MOS-LQ as a float (1.0-5.0) or None if unavailable."""
        if self.mos_lq == 127:
            return None
        return self.mos_lq / 10.0

    @property
    def mos_cq_score(self) -> Optional[float]:
        """MOS-CQ as a float (1.0-5.0) or None if unavailable."""
        if self.mos_cq == 127:
            return None
        return self.mos_cq / 10.0

    @property
    def r_factor_value(self) -> Optional[int]:
        """R-factor value or None if unavailable."""
        if self.r_factor == 127:
            return None
        return self.r_factor


@dataclass
class RTCPReport:
    """Parsed RTCP compound packet containing all report data."""
    packet_type: RTCPPacketType
    ssrc: int
    sender_info: Optional[SenderInfo] = None
    receiver_reports: list[ReceiverReportBlock] = field(default_factory=list)
    voip_metrics: Optional[VoIPMetricsBlock] = None
    timestamp: float = field(default_factory=time.time)
    raw_length: int = 0


@dataclass
class StreamQuality:
    """Aggregated quality metrics for an RTP stream over a time window."""
    ssrc: int
    call_id: str = ""
    packet_loss_pct: float = 0.0
    jitter_ms: float = 0.0
    round_trip_delay_ms: float = 0.0
    mos: float = 0.0
    r_factor: float = 0.0
    packets_sent: int = 0
    packets_received: int = 0
    packets_lost: int = 0
    burst_loss_pct: float = 0.0
    gap_loss_pct: float = 0.0
    jitter_buffer_nominal_ms: int = 0
    jitter_buffer_max_ms: int = 0
    last_updated: float = field(default_factory=time.time)
    report_count: int = 0


class RTCPAnalyzer:
    """RTCP packet parser and stream quality analyzer.

    Parses binary RTCP packets (SR, RR, XR) and maintains per-stream
    quality metrics with temporal aggregation.

    Example:
        analyzer = RTCPAnalyzer()

        # Parse an RTCP packet (binary data from network)
        report = analyzer.parse_packet(rtcp_data)

        # Process into stream quality
        analyzer.process_report(report, call_id="call-12345")

        # Get current quality for a stream
        quality = analyzer.get_stream_quality(ssrc=0x12345678)
    """

    def __init__(self, clock_rate: int = 8000) -> None:
        """Initialize the RTCP analyzer.

        Args:
            clock_rate: RTP clock rate in Hz (8000 for narrowband,
                16000 for wideband). Used to convert jitter from
                timestamp units to milliseconds.
        """
        self.clock_rate = clock_rate
        self._streams: dict[int, StreamQuality] = {}
        self._last_sr: dict[int, tuple[int, float]] = {}  # SSRC -> (LSR, receive_time)

    def parse_packet(self, data: bytes) -> list[RTCPReport]:
        """Parse an RTCP compound packet.

        RTCP packets are sent as compound packets containing multiple
        RTCP packet types. Per RFC 3550 Section 6.1, a compound packet
        must start with SR or RR.

        Args:
            data: Raw RTCP packet bytes.

        Returns:
            List of parsed RTCPReport objects.

        Raises:
            ValueError: If the packet is malformed or too short.
        """
        if len(data) < 8:
            raise ValueError(f"RTCP packet too short: {len(data)} bytes (minimum 8)")

        reports: list[RTCPReport] = []
        offset = 0

        while offset < len(data):
            if offset + 4 > len(data):
                logger.warning("Truncated RTCP header at offset %d", offset)
                break

            header = self._parse_header(data, offset)

            if header.version != 2:
                raise ValueError(
                    f"Invalid RTCP version {header.version} at offset {offset} "
                    f"(expected 2)"
                )

            packet_end = offset + header.length_bytes
            if packet_end > len(data):
                logger.warning(
                    "RTCP packet truncated: need %d bytes, have %d",
                    packet_end, len(data),
                )
                break

            try:
                if header.packet_type == RTCPPacketType.SR:
                    report = self._parse_sender_report(data, offset, header)
                    reports.append(report)
                elif header.packet_type == RTCPPacketType.RR:
                    report = self._parse_receiver_report(data, offset, header)
                    reports.append(report)
                elif header.packet_type == RTCPPacketType.XR:
                    report = self._parse_extended_report(data, offset, header)
                    reports.append(report)
                # Skip SDES, BYE, APP - not needed for quality monitoring
            except (struct.error, IndexError) as e:
                logger.error(
                    "Failed to parse RTCP packet type %d at offset %d: %s",
                    header.packet_type, offset, e,
                )

            offset = packet_end

        return reports

    def _parse_header(self, data: bytes, offset: int) -> RTCPHeader:
        """Parse the 4-byte RTCP common header."""
        first_byte, pt, length = struct.unpack_from("!BBH", data, offset)

        version = (first_byte >> 6) & 0x03
        padding = bool((first_byte >> 5) & 0x01)
        rc = first_byte & 0x1F

        return RTCPHeader(
            version=version,
            padding=padding,
            reception_count=rc,
            packet_type=pt,
            length_words=length,
        )

    def _parse_sender_report(
        self, data: bytes, offset: int, header: RTCPHeader
    ) -> RTCPReport:
        """Parse RTCP Sender Report (PT=200).

        SR format (after common header):
            SSRC (4 bytes)
            NTP timestamp MSW (4 bytes)
            NTP timestamp LSW (4 bytes)
            RTP timestamp (4 bytes)
            Sender packet count (4 bytes)
            Sender octet count (4 bytes)
            [Receiver report blocks...]
        """
        pos = offset + 4  # skip header

        ssrc = struct.unpack_from("!I", data, pos)[0]
        pos += 4

        ntp_msw, ntp_lsw, rtp_ts, pkt_count, oct_count = struct.unpack_from(
            "!IIIII", data, pos
        )
        pos += 20

        sender_info = SenderInfo(
            ntp_timestamp_msw=ntp_msw,
            ntp_timestamp_lsw=ntp_lsw,
            rtp_timestamp=rtp_ts,
            sender_packet_count=pkt_count,
            sender_octet_count=oct_count,
        )

        # Store SR info for RTT calculation
        # Middle 32 bits of NTP timestamp = MSW[15:0] + LSW[31:16]
        lsr = ((ntp_msw & 0xFFFF) << 16) | ((ntp_lsw >> 16) & 0xFFFF)
        self._last_sr[ssrc] = (lsr, time.time())

        # Parse receiver report blocks
        rr_blocks = self._parse_rr_blocks(data, pos, header.reception_count)

        return RTCPReport(
            packet_type=RTCPPacketType.SR,
            ssrc=ssrc,
            sender_info=sender_info,
            receiver_reports=rr_blocks,
            raw_length=header.length_bytes,
        )

    def _parse_receiver_report(
        self, data: bytes, offset: int, header: RTCPHeader
    ) -> RTCPReport:
        """Parse RTCP Receiver Report (PT=201).

        RR format (after common header):
            SSRC of reporter (4 bytes)
            [Receiver report blocks...]
        """
        pos = offset + 4
        ssrc = struct.unpack_from("!I", data, pos)[0]
        pos += 4

        rr_blocks = self._parse_rr_blocks(data, pos, header.reception_count)

        return RTCPReport(
            packet_type=RTCPPacketType.RR,
            ssrc=ssrc,
            receiver_reports=rr_blocks,
            raw_length=header.length_bytes,
        )

    def _parse_rr_blocks(
        self, data: bytes, offset: int, count: int
    ) -> list[ReceiverReportBlock]:
        """Parse receiver report blocks.

        Each block is 24 bytes:
            SSRC_n (4 bytes)
            Fraction lost (1 byte) + Cumulative lost (3 bytes)
            Extended highest sequence number (4 bytes)
            Interarrival jitter (4 bytes)
            Last SR timestamp (4 bytes)
            Delay since last SR (4 bytes)
        """
        blocks = []
        pos = offset

        for _ in range(count):
            if pos + 24 > len(data):
                break

            ssrc_n = struct.unpack_from("!I", data, pos)[0]
            pos += 4

            # Fraction lost (8 bits) + cumulative lost (24 bits)
            fl_cl = struct.unpack_from("!I", data, pos)[0]
            fraction_lost_raw = (fl_cl >> 24) & 0xFF
            cumulative_lost = fl_cl & 0x00FFFFFF
            # Handle 24-bit signed value for cumulative lost
            if cumulative_lost & 0x800000:
                cumulative_lost -= 0x1000000
            pos += 4

            highest_seq, jitter, lsr, dlsr = struct.unpack_from("!IIII", data, pos)
            pos += 16

            blocks.append(ReceiverReportBlock(
                ssrc=ssrc_n,
                fraction_lost=fraction_lost_raw / 256.0,
                cumulative_lost=cumulative_lost,
                highest_seq_num=highest_seq,
                interarrival_jitter=jitter,
                last_sr_timestamp=lsr,
                delay_since_last_sr=dlsr,
            ))

        return blocks

    def _parse_extended_report(
        self, data: bytes, offset: int, header: RTCPHeader
    ) -> RTCPReport:
        """Parse RTCP Extended Report (PT=207) per RFC 3611.

        XR format (after common header):
            SSRC (4 bytes)
            [XR blocks...]

        Each XR block has a 4-byte header:
            Block Type (1 byte)
            Type-specific (1 byte)
            Block Length (2 bytes, in 32-bit words)
        """
        pos = offset + 4
        ssrc = struct.unpack_from("!I", data, pos)[0]
        pos += 4

        report = RTCPReport(
            packet_type=RTCPPacketType.XR,
            ssrc=ssrc,
            raw_length=header.length_bytes,
        )

        packet_end = offset + header.length_bytes

        while pos + 4 <= packet_end:
            block_type, type_specific, block_length = struct.unpack_from("!BBH", data, pos)
            block_data_start = pos + 4
            block_data_end = block_data_start + block_length * 4

            if block_data_end > packet_end:
                logger.warning("XR block truncated at offset %d", pos)
                break

            if block_type == XRBlockType.VOIP_METRICS:
                report.voip_metrics = self._parse_voip_metrics_block(
                    data, block_data_start
                )

            pos = block_data_end

        return report

    def _parse_voip_metrics_block(
        self, data: bytes, offset: int
    ) -> VoIPMetricsBlock:
        """Parse VoIP Metrics Report Block per RFC 3611 Section 4.7.

        VoIP Metrics block format (after block header):
            SSRC of source (4 bytes)
            Loss rate (1) + Discard rate (1) + Burst density (1) + Gap density (1)
            Burst duration (2) + Gap duration (2)
            Round trip delay (2) + End system delay (2)
            Signal level (1) + Noise level (1) + RERL (1) + Gmin (1)
            R-factor (1) + Ext R-factor (1) + MOS-LQ (1) + MOS-CQ (1)
            RX config (1) + reserved (1) + JB nominal (2)
            JB maximum (2) + JB abs max (2)
        """
        pos = offset

        ssrc = struct.unpack_from("!I", data, pos)[0]
        pos += 4

        loss_rate, discard_rate, burst_density, gap_density = struct.unpack_from(
            "!BBBB", data, pos
        )
        pos += 4

        burst_dur, gap_dur = struct.unpack_from("!HH", data, pos)
        pos += 4

        rtt, end_sys_delay = struct.unpack_from("!HH", data, pos)
        pos += 4

        signal_lvl, noise_lvl, rerl, gmin = struct.unpack_from("!bbBB", data, pos)
        pos += 4

        r_factor, ext_r_factor, mos_lq, mos_cq = struct.unpack_from("!BBBB", data, pos)
        pos += 4

        rx_config, _reserved, jb_nominal = struct.unpack_from("!BBH", data, pos)
        pos += 4

        jb_max, jb_abs_max = struct.unpack_from("!HH", data, pos)

        return VoIPMetricsBlock(
            ssrc=ssrc,
            loss_rate=loss_rate,
            discard_rate=discard_rate,
            burst_density=burst_density,
            gap_density=gap_density,
            burst_duration=burst_dur,
            gap_duration=gap_dur,
            round_trip_delay=rtt,
            end_system_delay=end_sys_delay,
            signal_level=signal_lvl,
            noise_level=noise_lvl,
            rerl=rerl,
            gmin=gmin,
            r_factor=r_factor,
            ext_r_factor=ext_r_factor,
            mos_lq=mos_lq,
            mos_cq=mos_cq,
            rx_config=rx_config,
            jitter_buffer_nominal=jb_nominal,
            jitter_buffer_maximum=jb_max,
            jitter_buffer_abs_max=jb_abs_max,
        )

    def process_report(
        self, report: RTCPReport, call_id: str = ""
    ) -> list[StreamQuality]:
        """Process an RTCP report and update stream quality metrics.

        Extracts quality metrics from the report and updates the internal
        per-stream quality tracking. Computes RTT from SR/RR exchange
        when sufficient data is available.

        Args:
            report: Parsed RTCP report.
            call_id: Associated call identifier.

        Returns:
            List of updated StreamQuality objects.
        """
        updated: list[StreamQuality] = []

        # Process receiver report blocks
        for rr in report.receiver_reports:
            stream = self._get_or_create_stream(rr.ssrc, call_id)

            # Update loss metrics
            stream.packet_loss_pct = rr.fraction_lost_pct
            stream.packets_lost = rr.cumulative_lost

            # Update jitter (convert from timestamp units to ms)
            stream.jitter_ms = rr.interarrival_jitter * 1000.0 / self.clock_rate

            # Compute RTT if we have the matching SR
            rtt = self._compute_rtt(rr)
            if rtt is not None:
                stream.round_trip_delay_ms = rtt

            stream.last_updated = time.time()
            stream.report_count += 1
            updated.append(stream)

        # Process sender info
        if report.sender_info is not None:
            stream = self._get_or_create_stream(report.ssrc, call_id)
            stream.packets_sent = report.sender_info.sender_packet_count
            if stream not in updated:
                updated.append(stream)

        # Process VoIP metrics from XR
        if report.voip_metrics is not None:
            vm = report.voip_metrics
            stream = self._get_or_create_stream(vm.ssrc, call_id)

            stream.packet_loss_pct = vm.loss_rate_pct
            if vm.round_trip_delay > 0:
                stream.round_trip_delay_ms = float(vm.round_trip_delay)
            if vm.r_factor_value is not None:
                stream.r_factor = float(vm.r_factor_value)
            if vm.mos_lq_score is not None:
                stream.mos = vm.mos_lq_score
            stream.burst_loss_pct = vm.burst_density * 100.0 / 256.0
            stream.gap_loss_pct = vm.gap_density * 100.0 / 256.0
            stream.jitter_buffer_nominal_ms = vm.jitter_buffer_nominal
            stream.jitter_buffer_max_ms = vm.jitter_buffer_maximum

            stream.last_updated = time.time()
            stream.report_count += 1
            if stream not in updated:
                updated.append(stream)

        return updated

    def _compute_rtt(self, rr: ReceiverReportBlock) -> Optional[float]:
        """Compute round-trip time from SR/RR exchange.

        RTT = T_now - LSR - DLSR

        Where:
            T_now = Current time (when RR was received)
            LSR = Last SR timestamp from the RR (middle 32 bits of NTP)
            DLSR = Delay since last SR (in 1/65536 seconds)

        This requires that we previously received an SR from the source
        SSRC and stored its timestamp.

        Args:
            rr: Receiver report block containing LSR and DLSR.

        Returns:
            RTT in milliseconds, or None if cannot be computed.
        """
        if rr.last_sr_timestamp == 0:
            return None

        # Find the matching SR
        for ssrc, (lsr, recv_time) in self._last_sr.items():
            if lsr == rr.last_sr_timestamp:
                # RTT = now - recv_time_of_sr - DLSR
                # But more accurately from NTP: we use the wall clock
                dlsr_seconds = rr.delay_since_last_sr / 65536.0
                rtt = (time.time() - recv_time) - dlsr_seconds
                if rtt >= 0:
                    return rtt * 1000.0  # Convert to ms
                return None

        return None

    def _get_or_create_stream(self, ssrc: int, call_id: str) -> StreamQuality:
        """Get or create a StreamQuality tracker for the given SSRC."""
        if ssrc not in self._streams:
            self._streams[ssrc] = StreamQuality(ssrc=ssrc, call_id=call_id)
        stream = self._streams[ssrc]
        if call_id and not stream.call_id:
            stream.call_id = call_id
        return stream

    def get_stream_quality(self, ssrc: int) -> Optional[StreamQuality]:
        """Get current quality metrics for a stream.

        Args:
            ssrc: Synchronization source identifier.

        Returns:
            StreamQuality if the stream is being tracked, None otherwise.
        """
        return self._streams.get(ssrc)

    def get_all_streams(self) -> dict[int, StreamQuality]:
        """Get all tracked stream quality metrics."""
        return dict(self._streams)

    def remove_stream(self, ssrc: int) -> None:
        """Stop tracking a stream (e.g., after call ends).

        Args:
            ssrc: SSRC to remove.
        """
        self._streams.pop(ssrc, None)
        self._last_sr.pop(ssrc, None)

    def get_streams_for_call(self, call_id: str) -> list[StreamQuality]:
        """Get all streams associated with a call ID.

        Args:
            call_id: Call identifier.

        Returns:
            List of StreamQuality objects for the call.
        """
        return [s for s in self._streams.values() if s.call_id == call_id]

    def build_sender_report(
        self,
        ssrc: int,
        ntp_msw: int,
        ntp_lsw: int,
        rtp_timestamp: int,
        packet_count: int,
        octet_count: int,
        report_blocks: Optional[list[ReceiverReportBlock]] = None,
    ) -> bytes:
        """Build an RTCP Sender Report packet.

        Useful for testing and for generating RTCP traffic in
        simulation scenarios.

        Args:
            ssrc: SSRC of the sender.
            ntp_msw: NTP timestamp most significant word.
            ntp_lsw: NTP timestamp least significant word.
            rtp_timestamp: RTP timestamp.
            packet_count: Sender's total packet count.
            octet_count: Sender's total octet count.
            report_blocks: Optional receiver report blocks to include.

        Returns:
            Binary RTCP Sender Report packet.
        """
        blocks = report_blocks or []
        rc = len(blocks)

        # Header: V=2, P=0, RC, PT=200
        first_byte = (2 << 6) | (rc & 0x1F)

        # Packet body
        body = struct.pack(
            "!IIIII",
            ntp_msw, ntp_lsw, rtp_timestamp, packet_count, octet_count,
        )

        # Add report blocks
        for block in blocks:
            fl_cl = (int(block.fraction_lost * 256) << 24) | (block.cumulative_lost & 0x00FFFFFF)
            body += struct.pack(
                "!IIIII",
                block.ssrc,
                fl_cl,
                block.highest_seq_num,
                block.interarrival_jitter,
                block.last_sr_timestamp,
            )
            body += struct.pack("!I", block.delay_since_last_sr)

        # Total length in 32-bit words minus 1
        total_bytes = 4 + 4 + len(body)  # header + SSRC + body
        length_words = (total_bytes // 4) - 1

        # Build complete packet
        header = struct.pack("!BBH", first_byte, RTCPPacketType.SR, length_words)
        ssrc_bytes = struct.pack("!I", ssrc)

        return header + ssrc_bytes + body

    def build_receiver_report(
        self,
        ssrc: int,
        report_blocks: list[ReceiverReportBlock],
    ) -> bytes:
        """Build an RTCP Receiver Report packet.

        Args:
            ssrc: SSRC of the reporter.
            report_blocks: Receiver report blocks.

        Returns:
            Binary RTCP Receiver Report packet.
        """
        rc = len(report_blocks)
        first_byte = (2 << 6) | (rc & 0x1F)

        body = b""
        for block in report_blocks:
            fl_cl = (int(block.fraction_lost * 256) << 24) | (block.cumulative_lost & 0x00FFFFFF)
            body += struct.pack(
                "!IIIII",
                block.ssrc,
                fl_cl,
                block.highest_seq_num,
                block.interarrival_jitter,
                block.last_sr_timestamp,
            )
            body += struct.pack("!I", block.delay_since_last_sr)

        total_bytes = 4 + 4 + len(body)
        length_words = (total_bytes // 4) - 1

        header = struct.pack("!BBH", first_byte, RTCPPacketType.RR, length_words)
        ssrc_bytes = struct.pack("!I", ssrc)

        return header + ssrc_bytes + body

    def build_xr_voip_metrics(
        self,
        reporter_ssrc: int,
        source_ssrc: int,
        loss_rate: int = 0,
        discard_rate: int = 0,
        burst_density: int = 0,
        gap_density: int = 0,
        burst_duration: int = 0,
        gap_duration: int = 0,
        round_trip_delay: int = 0,
        end_system_delay: int = 0,
        signal_level: int = -30,
        noise_level: int = -70,
        rerl: int = 40,
        gmin: int = 16,
        r_factor: int = 80,
        ext_r_factor: int = 127,
        mos_lq: int = 40,
        mos_cq: int = 40,
        jb_nominal: int = 60,
        jb_maximum: int = 120,
        jb_abs_max: int = 200,
    ) -> bytes:
        """Build an RTCP XR packet with VoIP Metrics block.

        Args:
            reporter_ssrc: SSRC of the XR reporter.
            source_ssrc: SSRC of the source being reported.
            loss_rate: Loss rate (0-255, maps to 0-100%).
            discard_rate: Discard rate (0-255).
            burst_density: Burst density (0-255).
            gap_density: Gap density (0-255).
            burst_duration: Burst duration in ms.
            gap_duration: Gap duration in ms.
            round_trip_delay: RTT in ms.
            end_system_delay: End system delay in ms.
            signal_level: Signal level in dBm0 (signed).
            noise_level: Noise level in dBm0 (signed).
            rerl: Residual Echo Return Loss in dB.
            gmin: Gap threshold.
            r_factor: R-factor (0-100 or 127=unavailable).
            ext_r_factor: External R-factor.
            mos_lq: MOS-LQ (scaled by 10, or 127=unavailable).
            mos_cq: MOS-CQ (scaled by 10, or 127=unavailable).
            jb_nominal: Nominal jitter buffer size in ms.
            jb_maximum: Maximum jitter buffer size in ms.
            jb_abs_max: Absolute max jitter buffer size in ms.

        Returns:
            Binary RTCP XR packet with VoIP Metrics block.
        """
        # VoIP Metrics block (Block Type 7)
        xr_block = struct.pack("!BBH", XRBlockType.VOIP_METRICS, 0, 8)  # 8 words
        xr_block += struct.pack("!I", source_ssrc)
        xr_block += struct.pack("!BBBB", loss_rate, discard_rate, burst_density, gap_density)
        xr_block += struct.pack("!HH", burst_duration, gap_duration)
        xr_block += struct.pack("!HH", round_trip_delay, end_system_delay)
        xr_block += struct.pack("!bbBB", signal_level, noise_level, rerl, gmin)
        xr_block += struct.pack("!BBBB", r_factor, ext_r_factor, mos_lq, mos_cq)
        xr_block += struct.pack("!BBH", 0, 0, jb_nominal)  # rx_config, reserved, jb_nominal
        xr_block += struct.pack("!HH", jb_maximum, jb_abs_max)

        # XR header: V=2, P=0, reserved(RC=0), PT=207
        first_byte = (2 << 6)
        total_bytes = 4 + 4 + len(xr_block)
        length_words = (total_bytes // 4) - 1

        header = struct.pack("!BBH", first_byte, RTCPPacketType.XR, length_words)
        ssrc_bytes = struct.pack("!I", reporter_ssrc)

        return header + ssrc_bytes + xr_block
