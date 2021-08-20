"""
QoS Analyzer - Quality of Service Assessment Engine
====================================================

Analyzes network QoS parameters for VoIP traffic including DSCP marking
compliance, jitter buffer performance, codec quality assessment, and
network impairment detection.

In carrier-grade VoIP deployments, QoS is the cornerstone of voice
quality assurance. This analyzer implements the assessment framework
used by VoIP operations teams to monitor and troubleshoot quality issues.

Key QoS dimensions for VoIP:
    1. DSCP Marking: Ensures proper traffic prioritization (EF PHB for
       voice per RFC 2474/3246)
    2. Jitter Buffer Performance: Tracks buffer efficiency and late
       packet discard rates
    3. Codec Quality: Assesses codec-specific quality characteristics
    4. Network Impairment: Detects and classifies quality degradation

References:
    - RFC 2474 - Differentiated Services Field (DS Field) in IP headers
    - RFC 3246 - An Expedited Forwarding PHB
    - RFC 4594 - Configuration Guidelines for DiffServ Classes
    - ITU-T Y.1541 - Network Performance Objectives for IP-Based Services

Author: Gopala Rao Kambidi
"""

from __future__ import annotations

import time
import logging
import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from src.core.mos_calculator import MOSCalculator, CodecType, QualityMetrics

logger = logging.getLogger(__name__)


class DSCPValue(Enum):
    """Common DSCP (Differentiated Services Code Point) values.

    DSCP occupies the upper 6 bits of the IP ToS byte. For VoIP:
    - Voice media should be marked EF (46/0x2E)
    - Voice signaling (SIP) should be marked CS3 (24) or AF31 (26)
    - Video can be AF41 (34) or AF42 (36)
    """
    # Default and Best Effort
    BE = 0        # Best Effort (default)
    CS0 = 0       # Class Selector 0

    # Class Selector values
    CS1 = 8       # Scavenger/low priority
    CS2 = 16      # OAM
    CS3 = 24      # Signaling (SIP)
    CS4 = 32      # Real-time interactive
    CS5 = 40      # Broadcast video
    CS6 = 48      # Network control
    CS7 = 56      # Network control

    # Assured Forwarding classes
    AF11 = 10     # High throughput data (low drop)
    AF12 = 12     # High throughput data (medium drop)
    AF13 = 14     # High throughput data (high drop)
    AF21 = 18     # Low latency data (low drop)
    AF22 = 20     # Low latency data (medium drop)
    AF23 = 22     # Low latency data (high drop)
    AF31 = 26     # Multimedia streaming (low drop)
    AF32 = 28     # Multimedia streaming (medium drop)
    AF33 = 30     # Multimedia streaming (high drop)
    AF41 = 34     # Real-time interactive (low drop)
    AF42 = 36     # Real-time interactive (medium drop)
    AF43 = 38     # Real-time interactive (high drop)

    # Expedited Forwarding - Voice
    EF = 46       # Expedited Forwarding (voice media)


# DSCP names for display
DSCP_NAMES: dict[int, str] = {
    0: "BE/CS0", 8: "CS1", 16: "CS2", 24: "CS3", 32: "CS4",
    40: "CS5", 48: "CS6", 56: "CS7",
    10: "AF11", 12: "AF12", 14: "AF13",
    18: "AF21", 20: "AF22", 22: "AF23",
    26: "AF31", 28: "AF32", 30: "AF33",
    34: "AF41", 36: "AF42", 38: "AF43",
    46: "EF",
}


@dataclass
class DSCPAnalysis:
    """DSCP marking analysis result for a traffic flow."""
    expected_dscp: int
    expected_dscp_name: str
    observed_dscp: int
    observed_dscp_name: str
    is_compliant: bool
    remark_detected: bool  # True if DSCP was changed in transit
    packets_analyzed: int
    compliant_packets: int
    compliance_pct: float
    issue: str = ""


@dataclass
class JitterBufferMetrics:
    """Jitter buffer performance metrics.

    These metrics reflect how well the jitter buffer is compensating
    for network jitter. Poor jitter buffer performance is a common
    cause of voice quality issues even when network metrics appear
    acceptable.
    """
    nominal_size_ms: float
    current_size_ms: float
    max_size_ms: float
    packets_received: int = 0
    packets_played: int = 0
    packets_discarded_late: int = 0    # Arrived too late for playout
    packets_discarded_early: int = 0   # Buffer overflow
    packets_expanded: int = 0          # Silence expansion (underrun)
    packets_accelerated: int = 0       # Playout acceleration
    buffer_utilization_pct: float = 0.0
    late_discard_rate_pct: float = 0.0
    underrun_rate_pct: float = 0.0
    effectiveness_score: float = 100.0  # 0-100, higher is better

    def update_rates(self) -> None:
        """Recalculate derived rates from packet counts."""
        total = self.packets_received or 1
        self.late_discard_rate_pct = (self.packets_discarded_late / total) * 100.0
        self.underrun_rate_pct = (self.packets_expanded / total) * 100.0
        self.buffer_utilization_pct = min(
            100.0, (self.current_size_ms / max(self.max_size_ms, 1.0)) * 100.0
        )
        # Effectiveness: penalize late discards and underruns
        discard_penalty = min(50.0, self.late_discard_rate_pct * 10.0)
        underrun_penalty = min(30.0, self.underrun_rate_pct * 15.0)
        overflow_penalty = min(20.0, (self.packets_discarded_early / total) * 100.0 * 10.0)
        self.effectiveness_score = max(0.0, 100.0 - discard_penalty - underrun_penalty - overflow_penalty)


class ImpairmentType(str, Enum):
    """Types of network impairment affecting VoIP quality."""
    PACKET_LOSS = "packet_loss"
    EXCESSIVE_JITTER = "excessive_jitter"
    HIGH_DELAY = "high_delay"
    DSCP_REMARKING = "dscp_remarking"
    CODEC_DEGRADATION = "codec_degradation"
    JITTER_BUFFER_OVERFLOW = "jitter_buffer_overflow"
    BURST_LOSS = "burst_loss"
    CLOCK_DRIFT = "clock_drift"
    ONE_WAY_AUDIO = "one_way_audio"


@dataclass
class NetworkImpairment:
    """Detected network impairment."""
    impairment_type: ImpairmentType
    severity: str  # critical, major, minor, warning
    description: str
    metric_name: str
    metric_value: float
    threshold: float
    source_ip: str = ""
    call_id: str = ""
    detected_at: float = field(default_factory=time.time)

    @property
    def is_critical(self) -> bool:
        return self.severity == "critical"


@dataclass
class CodecQualityAssessment:
    """Codec-specific quality assessment."""
    codec_name: str
    codec_type: str
    bitrate_kbps: float
    is_wideband: bool
    intrinsic_mos: float        # MOS at zero impairment
    current_mos: float          # MOS under current conditions
    degradation_from_loss: float  # MOS reduction due to packet loss
    degradation_from_delay: float  # MOS reduction due to delay
    recommendation: str


@dataclass
class QoSReport:
    """Comprehensive QoS analysis report for a call or stream."""
    call_id: str
    timestamp: float = field(default_factory=time.time)
    dscp_analysis: Optional[DSCPAnalysis] = None
    jitter_buffer: Optional[JitterBufferMetrics] = None
    codec_assessment: Optional[CodecQualityAssessment] = None
    quality_metrics: Optional[QualityMetrics] = None
    impairments: list[NetworkImpairment] = field(default_factory=list)
    overall_score: float = 100.0  # Composite QoS score 0-100
    overall_category: str = "Excellent"

    def compute_overall(self) -> None:
        """Compute overall QoS score from components."""
        scores: list[float] = []

        if self.quality_metrics:
            # Normalize MOS (1-4.5) to 0-100
            mos_score = ((self.quality_metrics.mos - 1.0) / 3.5) * 100.0
            scores.append(mos_score)

        if self.jitter_buffer:
            scores.append(self.jitter_buffer.effectiveness_score)

        if self.dscp_analysis:
            scores.append(self.dscp_analysis.compliance_pct)

        if scores:
            # Weighted average: MOS matters most
            if len(scores) >= 3:
                self.overall_score = scores[0] * 0.6 + scores[1] * 0.25 + scores[2] * 0.15
            elif len(scores) >= 2:
                self.overall_score = scores[0] * 0.7 + scores[1] * 0.3
            else:
                self.overall_score = scores[0]

        # Reduce score for each impairment
        for imp in self.impairments:
            if imp.severity == "critical":
                self.overall_score *= 0.5
            elif imp.severity == "major":
                self.overall_score *= 0.7
            elif imp.severity == "minor":
                self.overall_score *= 0.9

        self.overall_score = max(0.0, min(100.0, self.overall_score))

        # Categorize
        if self.overall_score >= 90:
            self.overall_category = "Excellent"
        elif self.overall_score >= 75:
            self.overall_category = "Good"
        elif self.overall_score >= 60:
            self.overall_category = "Fair"
        elif self.overall_score >= 40:
            self.overall_category = "Poor"
        else:
            self.overall_category = "Bad"


class QoSAnalyzer:
    """QoS analysis engine for VoIP traffic.

    Provides comprehensive quality assessment including DSCP compliance,
    jitter buffer analysis, codec quality evaluation, and network
    impairment detection.

    Example:
        analyzer = QoSAnalyzer()

        # Analyze DSCP marking
        dscp_result = analyzer.analyze_dscp(
            expected=DSCPValue.EF.value,
            observed_values=[46, 46, 46, 0, 46],  # One remarked packet
        )

        # Assess codec quality
        codec_result = analyzer.assess_codec_quality(
            codec=CodecType.G711,
            packet_loss_pct=1.5,
            jitter_ms=25.0,
            delay_ms=120.0,
        )

        # Detect impairments
        impairments = analyzer.detect_impairments(
            packet_loss_pct=3.5,
            jitter_ms=45.0,
            delay_ms=250.0,
            dscp_compliant=True,
        )
    """

    # Impairment detection thresholds
    THRESHOLDS = {
        "packet_loss": {"warning": 0.5, "minor": 1.0, "major": 3.0, "critical": 5.0},
        "jitter_ms": {"warning": 20.0, "minor": 30.0, "major": 50.0, "critical": 100.0},
        "delay_ms": {"minor": 150.0, "major": 200.0, "critical": 300.0},
        "burst_ratio": {"minor": 1.5, "major": 2.0, "critical": 3.0},
    }

    def __init__(self, mos_calculator: Optional[MOSCalculator] = None) -> None:
        """Initialize QoS analyzer.

        Args:
            mos_calculator: MOSCalculator instance. Created with defaults
                if not provided.
        """
        self.mos_calculator = mos_calculator or MOSCalculator()
        self._jitter_buffers: dict[str, JitterBufferMetrics] = {}

    def analyze_dscp(
        self,
        expected: int,
        observed_values: list[int],
    ) -> DSCPAnalysis:
        """Analyze DSCP marking compliance for a traffic flow.

        Checks whether packets are marked with the expected DSCP value.
        In VoIP deployments, DSCP remarking by intermediate routers is a
        common cause of QoS degradation, as it can cause voice packets
        to lose their priority treatment.

        Args:
            expected: Expected DSCP value (46/EF for voice media).
            observed_values: List of observed DSCP values from packets.

        Returns:
            DSCPAnalysis with compliance assessment.
        """
        if not observed_values:
            return DSCPAnalysis(
                expected_dscp=expected,
                expected_dscp_name=DSCP_NAMES.get(expected, f"Unknown({expected})"),
                observed_dscp=expected,
                observed_dscp_name=DSCP_NAMES.get(expected, f"Unknown({expected})"),
                is_compliant=True,
                remark_detected=False,
                packets_analyzed=0,
                compliant_packets=0,
                compliance_pct=100.0,
            )

        compliant_count = sum(1 for v in observed_values if v == expected)
        total = len(observed_values)
        compliance_pct = (compliant_count / total) * 100.0

        # Most common observed value
        from collections import Counter
        observed_counter = Counter(observed_values)
        most_common_dscp = observed_counter.most_common(1)[0][0]

        remark_detected = most_common_dscp != expected and compliance_pct < 100.0
        is_compliant = compliance_pct >= 95.0  # Allow 5% tolerance

        issue = ""
        if remark_detected:
            issue = (
                f"DSCP remarking detected: expected {DSCP_NAMES.get(expected, str(expected))} "
                f"({expected}), but {100 - compliance_pct:.1f}% of packets marked as "
                f"{DSCP_NAMES.get(most_common_dscp, str(most_common_dscp))} ({most_common_dscp}). "
                f"Voice packets may lose QoS priority treatment."
            )

        return DSCPAnalysis(
            expected_dscp=expected,
            expected_dscp_name=DSCP_NAMES.get(expected, f"Unknown({expected})"),
            observed_dscp=most_common_dscp,
            observed_dscp_name=DSCP_NAMES.get(most_common_dscp, f"Unknown({most_common_dscp})"),
            is_compliant=is_compliant,
            remark_detected=remark_detected,
            packets_analyzed=total,
            compliant_packets=compliant_count,
            compliance_pct=round(compliance_pct, 2),
            issue=issue,
        )

    def analyze_jitter_buffer(
        self,
        stream_id: str,
        nominal_size_ms: float = 60.0,
        max_size_ms: float = 200.0,
        current_size_ms: float = 60.0,
        packets_received: int = 0,
        packets_played: int = 0,
        packets_discarded_late: int = 0,
        packets_discarded_early: int = 0,
        packets_expanded: int = 0,
        packets_accelerated: int = 0,
    ) -> JitterBufferMetrics:
        """Analyze jitter buffer performance for an RTP stream.

        The jitter buffer is critical for VoIP quality. It absorbs
        network jitter by buffering packets before playout. Key
        performance indicators:

        - Late discard rate: Packets arriving after their playout time.
          High rate indicates the buffer is too small for the jitter.
        - Underrun rate: Buffer empty events requiring silence insertion.
          High rate indicates too-aggressive adaptation.
        - Buffer utilization: How much of the buffer capacity is used.

        Args:
            stream_id: Unique stream identifier.
            nominal_size_ms: Configured nominal buffer size.
            max_size_ms: Maximum buffer size (for adaptive JB).
            current_size_ms: Current adaptive buffer depth.
            packets_received: Total packets received from network.
            packets_played: Packets successfully played out.
            packets_discarded_late: Late arrivals discarded.
            packets_discarded_early: Buffer overflow discards.
            packets_expanded: Silence expansion events (underrun).
            packets_accelerated: Playout acceleration events.

        Returns:
            JitterBufferMetrics with performance assessment.
        """
        metrics = JitterBufferMetrics(
            nominal_size_ms=nominal_size_ms,
            current_size_ms=current_size_ms,
            max_size_ms=max_size_ms,
            packets_received=packets_received,
            packets_played=packets_played,
            packets_discarded_late=packets_discarded_late,
            packets_discarded_early=packets_discarded_early,
            packets_expanded=packets_expanded,
            packets_accelerated=packets_accelerated,
        )
        metrics.update_rates()

        self._jitter_buffers[stream_id] = metrics
        return metrics

    def assess_codec_quality(
        self,
        codec: CodecType | str,
        packet_loss_pct: float = 0.0,
        jitter_ms: float = 0.0,
        delay_ms: float = 0.0,
    ) -> CodecQualityAssessment:
        """Assess voice quality for a specific codec under current conditions.

        Computes the intrinsic quality of the codec (at zero impairment)
        and compares with the quality under current network conditions
        to quantify degradation from loss, jitter, and delay.

        Args:
            codec: Voice codec being used.
            packet_loss_pct: Current packet loss percentage.
            jitter_ms: Current jitter in ms.
            delay_ms: Current one-way delay in ms.

        Returns:
            CodecQualityAssessment with quality analysis and recommendation.
        """
        # Intrinsic quality (zero impairment)
        intrinsic = self.mos_calculator.calculate(
            codec=codec, packet_loss_pct=0.0, jitter_ms=0.0, one_way_delay_ms=0.0,
        )

        # Quality with only delay
        with_delay = self.mos_calculator.calculate(
            codec=codec, packet_loss_pct=0.0, jitter_ms=0.0, one_way_delay_ms=delay_ms,
        )

        # Quality under current conditions
        current = self.mos_calculator.calculate(
            codec=codec, packet_loss_pct=packet_loss_pct,
            jitter_ms=jitter_ms, one_way_delay_ms=delay_ms,
        )

        delay_degradation = intrinsic.mos - with_delay.mos
        loss_degradation = with_delay.mos - current.mos

        profile = self.mos_calculator.get_codec_profile(codec)
        codec_name = profile.name if profile else str(codec)
        bitrate = profile.bitrate_kbps if profile else 0.0
        is_wideband = profile.wideband if profile else False

        # Generate recommendation
        recommendation = self._generate_codec_recommendation(
            codec_name, current.mos, packet_loss_pct, jitter_ms, delay_ms,
            loss_degradation, delay_degradation,
        )

        return CodecQualityAssessment(
            codec_name=codec_name,
            codec_type="wideband" if is_wideband else "narrowband",
            bitrate_kbps=bitrate,
            is_wideband=is_wideband,
            intrinsic_mos=round(intrinsic.mos, 2),
            current_mos=round(current.mos, 2),
            degradation_from_loss=round(loss_degradation, 2),
            degradation_from_delay=round(delay_degradation, 2),
            recommendation=recommendation,
        )

    def _generate_codec_recommendation(
        self,
        codec_name: str,
        current_mos: float,
        loss_pct: float,
        jitter_ms: float,
        delay_ms: float,
        loss_degradation: float,
        delay_degradation: float,
    ) -> str:
        """Generate actionable recommendation based on codec quality analysis."""
        parts: list[str] = []

        if current_mos >= 4.0:
            parts.append(f"{codec_name} performing well under current conditions.")
        elif current_mos >= 3.5:
            parts.append(f"{codec_name} quality acceptable but below optimal.")
        else:
            parts.append(f"{codec_name} quality degraded below acceptable threshold.")

        if loss_degradation > 0.5:
            parts.append(
                f"Packet loss ({loss_pct:.1f}%) is the primary quality impairment "
                f"(MOS reduction: {loss_degradation:.2f})."
            )
            if codec_name in ("G.711", "G.722"):
                parts.append(
                    "Consider switching to a more loss-resilient codec like Opus or G.729."
                )
            elif loss_pct > 3.0:
                parts.append(
                    "Loss exceeds codec PLC capability. Investigate network path for congestion."
                )

        if delay_degradation > 0.3:
            parts.append(
                f"Delay ({delay_ms:.0f}ms one-way) contributing to quality degradation "
                f"(MOS reduction: {delay_degradation:.2f})."
            )
            if delay_ms > 200:
                parts.append(
                    "One-way delay exceeds ITU-T G.114 recommendation of 150ms. "
                    "Review network path and routing."
                )

        if jitter_ms > 30:
            parts.append(
                f"Jitter ({jitter_ms:.0f}ms) is elevated. Verify jitter buffer sizing "
                f"and consider enabling adaptive jitter buffer."
            )

        return " ".join(parts)

    def detect_impairments(
        self,
        packet_loss_pct: float = 0.0,
        jitter_ms: float = 0.0,
        delay_ms: float = 0.0,
        burst_ratio: float = 1.0,
        dscp_compliant: bool = True,
        jitter_buffer_metrics: Optional[JitterBufferMetrics] = None,
        source_ip: str = "",
        call_id: str = "",
    ) -> list[NetworkImpairment]:
        """Detect network impairments from current metrics.

        Compares observed metrics against configurable thresholds to
        identify and classify network impairments affecting VoIP quality.

        Args:
            packet_loss_pct: Current packet loss percentage.
            jitter_ms: Current jitter in ms.
            delay_ms: Current one-way delay in ms.
            burst_ratio: Burst-to-random loss ratio.
            dscp_compliant: Whether DSCP marking is correct.
            jitter_buffer_metrics: Jitter buffer stats if available.
            source_ip: Source IP for alert context.
            call_id: Call ID for alert context.

        Returns:
            List of detected NetworkImpairment objects.
        """
        impairments: list[NetworkImpairment] = []

        # Check packet loss
        loss_thresholds = self.THRESHOLDS["packet_loss"]
        for severity in ("critical", "major", "minor", "warning"):
            if severity in loss_thresholds and packet_loss_pct >= loss_thresholds[severity]:
                impairments.append(NetworkImpairment(
                    impairment_type=ImpairmentType.PACKET_LOSS,
                    severity=severity,
                    description=f"Packet loss at {packet_loss_pct:.2f}% exceeds {severity} threshold",
                    metric_name="packet_loss_pct",
                    metric_value=packet_loss_pct,
                    threshold=loss_thresholds[severity],
                    source_ip=source_ip,
                    call_id=call_id,
                ))
                break  # Only report highest severity

        # Check jitter
        jitter_thresholds = self.THRESHOLDS["jitter_ms"]
        for severity in ("critical", "major", "minor", "warning"):
            if severity in jitter_thresholds and jitter_ms >= jitter_thresholds[severity]:
                impairments.append(NetworkImpairment(
                    impairment_type=ImpairmentType.EXCESSIVE_JITTER,
                    severity=severity,
                    description=f"Jitter at {jitter_ms:.1f}ms exceeds {severity} threshold",
                    metric_name="jitter_ms",
                    metric_value=jitter_ms,
                    threshold=jitter_thresholds[severity],
                    source_ip=source_ip,
                    call_id=call_id,
                ))
                break

        # Check delay
        delay_thresholds = self.THRESHOLDS["delay_ms"]
        for severity in ("critical", "major", "minor"):
            if severity in delay_thresholds and delay_ms >= delay_thresholds[severity]:
                impairments.append(NetworkImpairment(
                    impairment_type=ImpairmentType.HIGH_DELAY,
                    severity=severity,
                    description=(
                        f"One-way delay at {delay_ms:.0f}ms exceeds {severity} threshold. "
                        f"ITU-T G.114 recommends <150ms for good conversational quality."
                    ),
                    metric_name="delay_ms",
                    metric_value=delay_ms,
                    threshold=delay_thresholds[severity],
                    source_ip=source_ip,
                    call_id=call_id,
                ))
                break

        # Check burst loss
        burst_thresholds = self.THRESHOLDS["burst_ratio"]
        for severity in ("critical", "major", "minor"):
            if severity in burst_thresholds and burst_ratio >= burst_thresholds[severity]:
                impairments.append(NetworkImpairment(
                    impairment_type=ImpairmentType.BURST_LOSS,
                    severity=severity,
                    description=(
                        f"Burst loss ratio {burst_ratio:.2f} indicates bursty packet loss "
                        f"pattern which is more damaging to voice quality than random loss"
                    ),
                    metric_name="burst_ratio",
                    metric_value=burst_ratio,
                    threshold=burst_thresholds[severity],
                    source_ip=source_ip,
                    call_id=call_id,
                ))
                break

        # DSCP remarking
        if not dscp_compliant:
            impairments.append(NetworkImpairment(
                impairment_type=ImpairmentType.DSCP_REMARKING,
                severity="major",
                description=(
                    "DSCP remarking detected. Voice packets may not receive "
                    "Expedited Forwarding treatment, leading to increased "
                    "delay and loss during congestion."
                ),
                metric_name="dscp_compliant",
                metric_value=0.0,
                threshold=1.0,
                source_ip=source_ip,
                call_id=call_id,
            ))

        # Jitter buffer issues
        if jitter_buffer_metrics:
            if jitter_buffer_metrics.late_discard_rate_pct > 2.0:
                impairments.append(NetworkImpairment(
                    impairment_type=ImpairmentType.JITTER_BUFFER_OVERFLOW,
                    severity="major" if jitter_buffer_metrics.late_discard_rate_pct > 5.0 else "minor",
                    description=(
                        f"Jitter buffer late discard rate at "
                        f"{jitter_buffer_metrics.late_discard_rate_pct:.1f}%. "
                        f"Buffer may be undersized for current network jitter."
                    ),
                    metric_name="jb_late_discard_pct",
                    metric_value=jitter_buffer_metrics.late_discard_rate_pct,
                    threshold=2.0,
                    source_ip=source_ip,
                    call_id=call_id,
                ))

        return impairments

    def generate_qos_report(
        self,
        call_id: str,
        codec: CodecType | str = CodecType.G711,
        packet_loss_pct: float = 0.0,
        jitter_ms: float = 0.0,
        delay_ms: float = 0.0,
        burst_ratio: float = 1.0,
        dscp_values: Optional[list[int]] = None,
        jitter_buffer_stream_id: Optional[str] = None,
    ) -> QoSReport:
        """Generate a comprehensive QoS report for a call.

        Combines DSCP analysis, jitter buffer metrics, codec assessment,
        quality metrics, and impairment detection into a single report.

        Args:
            call_id: Call identifier.
            codec: Voice codec being used.
            packet_loss_pct: Packet loss percentage.
            jitter_ms: Jitter in ms.
            delay_ms: One-way delay in ms.
            burst_ratio: Burst-to-random loss ratio.
            dscp_values: Observed DSCP values for compliance check.
            jitter_buffer_stream_id: Stream ID for JB metrics lookup.

        Returns:
            QoSReport with comprehensive quality assessment.
        """
        report = QoSReport(call_id=call_id)

        # DSCP analysis
        dscp_compliant = True
        if dscp_values is not None:
            report.dscp_analysis = self.analyze_dscp(
                expected=DSCPValue.EF.value,
                observed_values=dscp_values,
            )
            dscp_compliant = report.dscp_analysis.is_compliant

        # Jitter buffer metrics
        if jitter_buffer_stream_id and jitter_buffer_stream_id in self._jitter_buffers:
            report.jitter_buffer = self._jitter_buffers[jitter_buffer_stream_id]

        # Codec quality assessment
        report.codec_assessment = self.assess_codec_quality(
            codec=codec,
            packet_loss_pct=packet_loss_pct,
            jitter_ms=jitter_ms,
            delay_ms=delay_ms,
        )

        # MOS/R-factor calculation
        report.quality_metrics = self.mos_calculator.calculate(
            codec=codec,
            packet_loss_pct=packet_loss_pct,
            jitter_ms=jitter_ms,
            one_way_delay_ms=delay_ms,
            burst_ratio=burst_ratio,
        )

        # Impairment detection
        report.impairments = self.detect_impairments(
            packet_loss_pct=packet_loss_pct,
            jitter_ms=jitter_ms,
            delay_ms=delay_ms,
            burst_ratio=burst_ratio,
            dscp_compliant=dscp_compliant,
            jitter_buffer_metrics=report.jitter_buffer,
            call_id=call_id,
        )

        # Compute overall score
        report.compute_overall()

        return report
