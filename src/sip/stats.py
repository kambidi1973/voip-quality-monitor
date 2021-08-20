"""
SIP Statistics Calculator - Telecom KPI Engine
===============================================

Calculates standard telecom Key Performance Indicators (KPIs) from SIP
dialog tracking data. These KPIs are the primary metrics used by carrier
operations teams to assess voice service health.

Key Metrics:
    - ASR (Answer Seizure Ratio): Percentage of call attempts that are
      answered. Industry standard KPI for route quality.
      Formula: (Answered Calls / Total Seizures) * 100

    - NER (Network Effectiveness Ratio): ITU-T E.425 metric that isolates
      network performance from user behavior. Excludes user-caused failures
      (busy, no answer, reject) from the failure count.
      Formula: (Answered + User_Busy + Ring_No_Answer + Rejected) / Total * 100

    - PDD (Post-Dial Delay): Time from INVITE to first alerting response
      (180 Ringing or 183 Session Progress). Critical user experience metric.

    - ABR (Average Busy-hour Rate): Call attempts per busy hour.

    - ACD (Average Call Duration): Mean duration of answered calls.

References:
    - ITU-T E.425 - Network management procedures for international voice
    - ITU-T E.600 - Terms and definitions of traffic engineering
    - RFC 6076 - Basic Telephony SIP End-to-End Performance Metrics

Author: Gopala Rao Kambidi
"""

from __future__ import annotations

import time
import logging
from dataclasses import dataclass, field
from typing import Any, Optional

from src.sip.flow_tracker import (
    SIPDialog,
    SIPFlowTracker,
    FailureCategory,
)

logger = logging.getLogger(__name__)


@dataclass
class SIPKPIs:
    """Computed SIP Key Performance Indicators.

    Attributes:
        asr: Answer Seizure Ratio (0-100%).
        ner: Network Effectiveness Ratio (0-100%).
        pdd_avg_ms: Average Post-Dial Delay in milliseconds.
        pdd_p95_ms: 95th percentile PDD in milliseconds.
        pdd_max_ms: Maximum PDD in milliseconds.
        acd_seconds: Average Call Duration in seconds.
        total_seizures: Total call attempts in the measurement window.
        answered_calls: Number of calls that were answered.
        failed_calls: Number of calls that failed.
        busy_calls: Number of calls that got busy response.
        no_answer_calls: Number of calls with no answer / timeout.
        network_failures: Number of calls that failed due to network issues.
        avg_setup_time_ms: Average call setup time (INVITE to 200 OK).
        avg_mos: Average MOS across all answered calls.
        calls_below_mos_threshold: Calls with average MOS below 3.5.
        measurement_window_seconds: Duration of the measurement window.
        timestamp: When these KPIs were computed.
    """
    asr: float = 0.0
    ner: float = 0.0
    pdd_avg_ms: float = 0.0
    pdd_p95_ms: float = 0.0
    pdd_max_ms: float = 0.0
    acd_seconds: float = 0.0
    total_seizures: int = 0
    answered_calls: int = 0
    failed_calls: int = 0
    busy_calls: int = 0
    no_answer_calls: int = 0
    network_failures: int = 0
    avg_setup_time_ms: float = 0.0
    avg_mos: float = 0.0
    calls_below_mos_threshold: int = 0
    measurement_window_seconds: float = 0.0
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        """Serialize KPIs to dictionary."""
        return {
            "asr": round(self.asr, 2),
            "ner": round(self.ner, 2),
            "pdd_avg_ms": round(self.pdd_avg_ms, 2),
            "pdd_p95_ms": round(self.pdd_p95_ms, 2),
            "pdd_max_ms": round(self.pdd_max_ms, 2),
            "acd_seconds": round(self.acd_seconds, 2),
            "total_seizures": self.total_seizures,
            "answered_calls": self.answered_calls,
            "failed_calls": self.failed_calls,
            "busy_calls": self.busy_calls,
            "no_answer_calls": self.no_answer_calls,
            "network_failures": self.network_failures,
            "avg_setup_time_ms": round(self.avg_setup_time_ms, 2),
            "avg_mos": round(self.avg_mos, 2),
            "calls_below_mos_threshold": self.calls_below_mos_threshold,
            "measurement_window_seconds": round(self.measurement_window_seconds, 2),
            "timestamp": self.timestamp,
        }


@dataclass
class RouteStats:
    """Per-route (trunk/destination) statistics.

    Attributes:
        route_id: Identifier for the route (trunk group, destination IP, etc.).
        kpis: Computed KPIs for this route.
        failure_breakdown: Count of failures by category.
        codec_distribution: Distribution of codecs used.
        top_failure_codes: Most frequent SIP failure response codes.
    """
    route_id: str
    kpis: SIPKPIs = field(default_factory=SIPKPIs)
    failure_breakdown: dict[str, int] = field(default_factory=dict)
    codec_distribution: dict[str, int] = field(default_factory=dict)
    top_failure_codes: dict[int, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize route stats to dictionary."""
        return {
            "route_id": self.route_id,
            "kpis": self.kpis.to_dict(),
            "failure_breakdown": self.failure_breakdown,
            "codec_distribution": self.codec_distribution,
            "top_failure_codes": self.top_failure_codes,
        }


# Failure categories that count as "user-caused" for NER calculation.
# NER excludes these because they reflect user behavior, not network issues.
USER_CAUSED_FAILURES = {
    FailureCategory.USER_BUSY,
    FailureCategory.NO_ANSWER,
    FailureCategory.REJECTED,
    FailureCategory.CANCELLED,
}


class SIPStats:
    """SIP statistics calculator for telecom KPIs.

    Computes ASR, NER, PDD, ACD, and other KPIs from SIP dialog data.
    Supports per-route statistics, time-windowed calculations, and
    trend analysis.

    Example:
        tracker = SIPFlowTracker()
        stats = SIPStats(tracker)

        # ... process some SIP messages through the tracker ...

        # Get overall KPIs
        kpis = stats.compute_kpis()
        print(f"ASR: {kpis.asr:.1f}%, NER: {kpis.ner:.1f}%")

        # Get per-route stats
        route_stats = stats.compute_route_stats()
        for route in route_stats:
            print(f"Route {route.route_id}: ASR={route.kpis.asr:.1f}%")
    """

    def __init__(
        self,
        flow_tracker: SIPFlowTracker,
        mos_threshold: float = 3.5,
    ) -> None:
        """Initialize the SIP statistics calculator.

        Args:
            flow_tracker: SIPFlowTracker instance providing dialog data.
            mos_threshold: MOS threshold for quality-related KPIs.
        """
        self.flow_tracker = flow_tracker
        self.mos_threshold = mos_threshold
        self._kpi_history: list[SIPKPIs] = []

    def compute_kpis(
        self,
        dialogs: Optional[list[SIPDialog]] = None,
        window_seconds: Optional[float] = None,
    ) -> SIPKPIs:
        """Compute KPIs from dialog data.

        Args:
            dialogs: Specific dialogs to analyze. If None, uses all
                completed dialogs from the flow tracker.
            window_seconds: If provided, only include dialogs from the
                last N seconds.

        Returns:
            Computed SIPKPIs.
        """
        if dialogs is None:
            dialogs = self.flow_tracker.get_completed_dialogs(limit=100000)
            # Also include active answered calls
            dialogs.extend(
                d for d in self.flow_tracker.get_active_dialogs()
                if d.is_answered
            )

        # Filter by time window if specified
        if window_seconds is not None:
            cutoff = time.time() - window_seconds
            dialogs = [d for d in dialogs if d.invite_time >= cutoff]

        if not dialogs:
            return SIPKPIs(
                measurement_window_seconds=window_seconds or 0.0,
            )

        total = len(dialogs)
        answered = [d for d in dialogs if d.is_answered]
        answered_count = len(answered)

        # Categorize failures
        busy_count = sum(
            1 for d in dialogs if d.failure_category == FailureCategory.USER_BUSY
        )
        no_answer_count = sum(
            1 for d in dialogs if d.failure_category == FailureCategory.NO_ANSWER
        )
        rejected_count = sum(
            1 for d in dialogs if d.failure_category == FailureCategory.REJECTED
        )
        cancelled_count = sum(
            1 for d in dialogs if d.failure_category == FailureCategory.CANCELLED
        )
        network_failures = sum(
            1 for d in dialogs
            if d.failure_category in (
                FailureCategory.NETWORK_FAILURE,
                FailureCategory.SERVICE_UNAVAILABLE,
                FailureCategory.DESTINATION_UNREACHABLE,
            )
        )
        failed_count = total - answered_count - cancelled_count

        # ASR: Answer Seizure Ratio
        # ASR = (Answered / Total Seizures) * 100
        # Note: CANCEL is typically excluded from seizures in some definitions
        seizures = total - cancelled_count
        asr = (answered_count / seizures * 100.0) if seizures > 0 else 0.0

        # NER: Network Effectiveness Ratio (ITU-T E.425)
        # NER = (Answered + User_Busy + No_Answer + Rejected) / Total * 100
        # NER isolates network performance by treating user-caused failures
        # (busy, no answer, reject) as "successful" from the network perspective
        user_caused = busy_count + no_answer_count + rejected_count
        ner_numerator = answered_count + user_caused
        ner = (ner_numerator / seizures * 100.0) if seizures > 0 else 0.0

        # PDD: Post-Dial Delay
        pdd_values = [
            d.pdd_ms for d in dialogs if d.pdd_ms > 0
        ]
        pdd_avg = sum(pdd_values) / len(pdd_values) if pdd_values else 0.0
        pdd_p95 = self._percentile(pdd_values, 95.0) if pdd_values else 0.0
        pdd_max = max(pdd_values) if pdd_values else 0.0

        # ACD: Average Call Duration
        durations = [
            d.call_duration_seconds for d in answered
            if d.call_duration_seconds > 0
        ]
        acd = sum(durations) / len(durations) if durations else 0.0

        # Average setup time
        setup_times = [
            d.call_setup_time_ms for d in answered
            if d.call_setup_time_ms > 0
        ]
        avg_setup = sum(setup_times) / len(setup_times) if setup_times else 0.0

        # Average MOS
        mos_values = [d.average_mos for d in answered if d.average_mos > 0]
        avg_mos = sum(mos_values) / len(mos_values) if mos_values else 0.0
        below_threshold = sum(
            1 for m in mos_values if m < self.mos_threshold
        )

        # Compute measurement window
        if dialogs:
            earliest = min(d.invite_time for d in dialogs)
            latest = max(
                d.end_time if d.end_time > 0 else d.invite_time
                for d in dialogs
            )
            window = latest - earliest
        else:
            window = window_seconds or 0.0

        kpis = SIPKPIs(
            asr=asr,
            ner=ner,
            pdd_avg_ms=pdd_avg,
            pdd_p95_ms=pdd_p95,
            pdd_max_ms=pdd_max,
            acd_seconds=acd,
            total_seizures=seizures,
            answered_calls=answered_count,
            failed_calls=failed_count,
            busy_calls=busy_count,
            no_answer_calls=no_answer_count,
            network_failures=network_failures,
            avg_setup_time_ms=avg_setup,
            avg_mos=avg_mos,
            calls_below_mos_threshold=below_threshold,
            measurement_window_seconds=window,
        )

        self._kpi_history.append(kpis)
        return kpis

    def compute_route_stats(
        self,
        route_field: str = "destination_ip",
        window_seconds: Optional[float] = None,
    ) -> list[RouteStats]:
        """Compute per-route statistics.

        Groups dialogs by the specified route field and computes KPIs
        for each group.

        Args:
            route_field: The SIPDialog field to group by. Common values:
                'destination_ip', 'source_ip', 'to_uri'.
            window_seconds: If provided, only include recent dialogs.

        Returns:
            List of RouteStats, one per unique route.
        """
        all_dialogs = self.flow_tracker.get_completed_dialogs(limit=100000)
        all_dialogs.extend(
            d for d in self.flow_tracker.get_active_dialogs()
            if d.is_answered
        )

        if window_seconds is not None:
            cutoff = time.time() - window_seconds
            all_dialogs = [d for d in all_dialogs if d.invite_time >= cutoff]

        # Group by route
        route_groups: dict[str, list[SIPDialog]] = {}
        for dialog in all_dialogs:
            route_id = getattr(dialog, route_field, "unknown")
            if not route_id:
                route_id = "unknown"
            route_groups.setdefault(route_id, []).append(dialog)

        results: list[RouteStats] = []
        for route_id, dialogs in route_groups.items():
            kpis = self.compute_kpis(dialogs=dialogs, window_seconds=window_seconds)

            # Failure breakdown
            failure_breakdown: dict[str, int] = {}
            for d in dialogs:
                if d.failure_category != FailureCategory.NONE:
                    cat = d.failure_category.value
                    failure_breakdown[cat] = failure_breakdown.get(cat, 0) + 1

            # Codec distribution
            codec_dist: dict[str, int] = {}
            for d in dialogs:
                if d.codec:
                    codec_dist[d.codec] = codec_dist.get(d.codec, 0) + 1

            # Top failure codes
            failure_codes: dict[int, int] = {}
            for d in dialogs:
                if d.final_response_code >= 400:
                    code = d.final_response_code
                    failure_codes[code] = failure_codes.get(code, 0) + 1

            results.append(RouteStats(
                route_id=route_id,
                kpis=kpis,
                failure_breakdown=failure_breakdown,
                codec_distribution=codec_dist,
                top_failure_codes=failure_codes,
            ))

        return sorted(results, key=lambda r: r.kpis.total_seizures, reverse=True)

    def get_kpi_history(self, limit: int = 100) -> list[SIPKPIs]:
        """Get historical KPI snapshots.

        Args:
            limit: Maximum number of snapshots to return.

        Returns:
            List of SIPKPIs, most recent first.
        """
        return list(reversed(self._kpi_history[-limit:]))

    def get_pdd_distribution(
        self, buckets_ms: Optional[list[float]] = None,
    ) -> dict[str, int]:
        """Get PDD distribution across defined buckets.

        Useful for SLA analysis where specific PDD thresholds must be met
        (e.g., 95% of calls must have PDD < 3000ms).

        Args:
            buckets_ms: Bucket boundaries in ms. Defaults to standard
                telecom PDD buckets.

        Returns:
            Dictionary mapping bucket labels to call counts.
        """
        if buckets_ms is None:
            buckets_ms = [500, 1000, 2000, 3000, 5000, 10000]

        all_dialogs = self.flow_tracker.get_completed_dialogs(limit=100000)
        pdd_values = [d.pdd_ms for d in all_dialogs if d.pdd_ms > 0]

        distribution: dict[str, int] = {}
        prev = 0.0
        for bucket in sorted(buckets_ms):
            label = f"{prev:.0f}-{bucket:.0f}ms"
            count = sum(1 for p in pdd_values if prev <= p < bucket)
            distribution[label] = count
            prev = bucket

        # Final bucket for values above the last boundary
        label = f">{buckets_ms[-1]:.0f}ms"
        distribution[label] = sum(1 for p in pdd_values if p >= buckets_ms[-1])

        return distribution

    @staticmethod
    def _percentile(values: list[float], pct: float) -> float:
        """Calculate the Nth percentile of a list of values.

        Uses linear interpolation between data points.

        Args:
            values: List of numeric values.
            pct: Percentile to compute (0-100).

        Returns:
            The percentile value.
        """
        if not values:
            return 0.0

        sorted_values = sorted(values)
        n = len(sorted_values)

        if n == 1:
            return sorted_values[0]

        # Rank for the desired percentile
        k = (pct / 100.0) * (n - 1)
        f = int(k)
        c = f + 1

        if c >= n:
            return sorted_values[-1]

        # Linear interpolation
        d = k - f
        return sorted_values[f] + d * (sorted_values[c] - sorted_values[f])
