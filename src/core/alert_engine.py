"""
Alert Engine - Quality Degradation Alerting System
===================================================

Monitors VoIP quality metrics in real time and generates alerts when
thresholds are breached. Supports configurable thresholds for MOS,
packet loss, jitter, delay, and SIP KPIs (ASR, NER).

Implements alert deduplication, severity escalation, cooldown windows,
and webhook notification delivery.

References:
    - ITU-T G.107 - Quality thresholds based on R-factor/MOS mapping
    - ITU-T Y.1541 - Network performance objectives for IP services

Author: Gopala Rao Kambidi
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Coroutine, Optional

logger = logging.getLogger(__name__)


class AlertSeverity(str, Enum):
    """Alert severity levels, ordered from most to least critical."""
    CRITICAL = "critical"
    MAJOR = "major"
    MINOR = "minor"
    WARNING = "warning"
    INFO = "info"


class AlertMetricType(str, Enum):
    """Metric types that can trigger alerts."""
    MOS = "mos"
    R_FACTOR = "r_factor"
    PACKET_LOSS = "packet_loss"
    JITTER = "jitter"
    DELAY = "delay"
    ASR = "asr"
    NER = "ner"
    CALL_SETUP_TIME = "call_setup_time"
    PDD = "pdd"


@dataclass
class AlertThreshold:
    """A single alert threshold definition.

    Attributes:
        metric: The metric being monitored.
        severity: Alert severity when threshold is breached.
        direction: 'above' for upper-bound alerts, 'below' for lower-bound.
        value: The threshold value.
        message: Human-readable alert message template.
    """
    metric: AlertMetricType
    severity: AlertSeverity
    direction: str  # "above" or "below"
    value: float
    message: str


@dataclass
class Alert:
    """A generated alert instance.

    Attributes:
        alert_id: Unique alert identifier.
        metric_type: The metric that triggered the alert.
        severity: Alert severity level.
        message: Human-readable description.
        metric_value: The observed metric value.
        threshold_value: The threshold that was breached.
        source: Source identifier (IP, call ID, trunk, etc.).
        call_id: Associated call ID if applicable.
        timestamp: When the alert was generated (Unix epoch).
        acknowledged: Whether the alert has been acknowledged.
        resolved: Whether the condition has cleared.
        resolved_at: Timestamp when the alert was resolved.
    """
    alert_id: str
    metric_type: AlertMetricType
    severity: AlertSeverity
    message: str
    metric_value: float
    threshold_value: float
    source: str = ""
    call_id: str = ""
    timestamp: float = field(default_factory=time.time)
    acknowledged: bool = False
    resolved: bool = False
    resolved_at: Optional[float] = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize alert to dictionary."""
        return {
            "alert_id": self.alert_id,
            "metric_type": self.metric_type.value,
            "severity": self.severity.value,
            "message": self.message,
            "metric_value": self.metric_value,
            "threshold_value": self.threshold_value,
            "source": self.source,
            "call_id": self.call_id,
            "timestamp": self.timestamp,
            "acknowledged": self.acknowledged,
            "resolved": self.resolved,
            "resolved_at": self.resolved_at,
        }


# Default alert thresholds per the project specification:
#   MOS < 3.5, packet loss > 1%, jitter > 30ms
DEFAULT_THRESHOLDS: list[AlertThreshold] = [
    # MOS thresholds
    AlertThreshold(
        metric=AlertMetricType.MOS, severity=AlertSeverity.CRITICAL,
        direction="below", value=2.5,
        message="MOS score critically low ({value:.2f}) - severe voice quality degradation",
    ),
    AlertThreshold(
        metric=AlertMetricType.MOS, severity=AlertSeverity.MAJOR,
        direction="below", value=3.0,
        message="MOS score below acceptable threshold ({value:.2f}) - noticeable quality issues",
    ),
    AlertThreshold(
        metric=AlertMetricType.MOS, severity=AlertSeverity.MINOR,
        direction="below", value=3.5,
        message="MOS score degraded ({value:.2f}) - slight quality reduction",
    ),
    AlertThreshold(
        metric=AlertMetricType.MOS, severity=AlertSeverity.WARNING,
        direction="below", value=4.0,
        message="MOS score below target ({value:.2f}) - monitor for further degradation",
    ),

    # Packet loss thresholds
    AlertThreshold(
        metric=AlertMetricType.PACKET_LOSS, severity=AlertSeverity.CRITICAL,
        direction="above", value=5.0,
        message="Packet loss critically high ({value:.2f}%) - call quality severely impacted",
    ),
    AlertThreshold(
        metric=AlertMetricType.PACKET_LOSS, severity=AlertSeverity.MAJOR,
        direction="above", value=3.0,
        message="Packet loss exceeds acceptable threshold ({value:.2f}%)",
    ),
    AlertThreshold(
        metric=AlertMetricType.PACKET_LOSS, severity=AlertSeverity.MINOR,
        direction="above", value=1.0,
        message="Packet loss detected ({value:.2f}%) - potential quality impact",
    ),
    AlertThreshold(
        metric=AlertMetricType.PACKET_LOSS, severity=AlertSeverity.WARNING,
        direction="above", value=0.5,
        message="Slight packet loss observed ({value:.2f}%)",
    ),

    # Jitter thresholds
    AlertThreshold(
        metric=AlertMetricType.JITTER, severity=AlertSeverity.CRITICAL,
        direction="above", value=100.0,
        message="Jitter critically high ({value:.1f}ms) - voice breakup likely",
    ),
    AlertThreshold(
        metric=AlertMetricType.JITTER, severity=AlertSeverity.MAJOR,
        direction="above", value=50.0,
        message="Jitter exceeds acceptable threshold ({value:.1f}ms)",
    ),
    AlertThreshold(
        metric=AlertMetricType.JITTER, severity=AlertSeverity.MINOR,
        direction="above", value=30.0,
        message="Jitter elevated ({value:.1f}ms) - jitter buffer may compensate",
    ),
    AlertThreshold(
        metric=AlertMetricType.JITTER, severity=AlertSeverity.WARNING,
        direction="above", value=20.0,
        message="Jitter slightly elevated ({value:.1f}ms)",
    ),

    # Delay thresholds
    AlertThreshold(
        metric=AlertMetricType.DELAY, severity=AlertSeverity.CRITICAL,
        direction="above", value=300.0,
        message="One-way delay critically high ({value:.0f}ms) - conversation impossible",
    ),
    AlertThreshold(
        metric=AlertMetricType.DELAY, severity=AlertSeverity.MAJOR,
        direction="above", value=200.0,
        message="One-way delay excessive ({value:.0f}ms) - noticeable conversation difficulty",
    ),
    AlertThreshold(
        metric=AlertMetricType.DELAY, severity=AlertSeverity.MINOR,
        direction="above", value=150.0,
        message="One-way delay elevated ({value:.0f}ms) - approaching ITU-T G.114 limit",
    ),

    # ASR thresholds
    AlertThreshold(
        metric=AlertMetricType.ASR, severity=AlertSeverity.CRITICAL,
        direction="below", value=30.0,
        message="ASR critically low ({value:.1f}%) - major call completion issues",
    ),
    AlertThreshold(
        metric=AlertMetricType.ASR, severity=AlertSeverity.MAJOR,
        direction="below", value=50.0,
        message="ASR below acceptable threshold ({value:.1f}%)",
    ),
    AlertThreshold(
        metric=AlertMetricType.ASR, severity=AlertSeverity.MINOR,
        direction="below", value=65.0,
        message="ASR below target ({value:.1f}%)",
    ),

    # NER thresholds
    AlertThreshold(
        metric=AlertMetricType.NER, severity=AlertSeverity.CRITICAL,
        direction="below", value=85.0,
        message="NER critically low ({value:.1f}%) - network-level call failures",
    ),
    AlertThreshold(
        metric=AlertMetricType.NER, severity=AlertSeverity.MAJOR,
        direction="below", value=90.0,
        message="NER below acceptable threshold ({value:.1f}%)",
    ),
    AlertThreshold(
        metric=AlertMetricType.NER, severity=AlertSeverity.MINOR,
        direction="below", value=95.0,
        message="NER below target ({value:.1f}%)",
    ),
]


class AlertEngine:
    """Real-time alert engine for VoIP quality monitoring.

    Evaluates incoming metric values against configurable thresholds,
    generates alerts with deduplication and cooldown, and dispatches
    notifications via registered callbacks.

    Example:
        engine = AlertEngine()

        # Register a notification callback
        async def send_to_slack(alert: Alert) -> None:
            ...

        engine.register_callback(send_to_slack)

        # Evaluate metrics
        alerts = await engine.evaluate(
            metric_type=AlertMetricType.MOS,
            value=2.8,
            source="10.0.1.5",
            call_id="call-12345",
        )
    """

    def __init__(
        self,
        thresholds: Optional[list[AlertThreshold]] = None,
        dedup_window_seconds: float = 300.0,
        max_alerts_per_window: int = 5,
    ) -> None:
        """Initialize the alert engine.

        Args:
            thresholds: Alert threshold definitions. Uses defaults if None.
            dedup_window_seconds: Minimum time between duplicate alerts
                for the same metric/source combination.
            max_alerts_per_window: Maximum alerts per dedup window per source.
        """
        self.thresholds = thresholds or list(DEFAULT_THRESHOLDS)
        self.dedup_window = dedup_window_seconds
        self.max_alerts_per_window = max_alerts_per_window

        self._alert_counter: int = 0
        self._active_alerts: dict[str, Alert] = {}
        self._alert_history: list[Alert] = []
        self._last_alert_time: dict[str, float] = {}  # dedup key -> timestamp
        self._alert_counts: dict[str, int] = {}  # dedup key -> count in window
        self._callbacks: list[Callable[[Alert], Coroutine[Any, Any, None]]] = []

    def register_callback(
        self, callback: Callable[[Alert], Coroutine[Any, Any, None]]
    ) -> None:
        """Register an async callback for alert notifications.

        Args:
            callback: Async function that receives an Alert object.
        """
        self._callbacks.append(callback)

    def _generate_alert_id(self) -> str:
        """Generate a unique alert ID."""
        self._alert_counter += 1
        return f"ALT-{int(time.time())}-{self._alert_counter:06d}"

    def _dedup_key(
        self, metric_type: AlertMetricType, severity: AlertSeverity, source: str
    ) -> str:
        """Generate a deduplication key for alert suppression."""
        return f"{metric_type.value}:{severity.value}:{source}"

    def _is_deduplicated(self, dedup_key: str) -> bool:
        """Check if an alert should be suppressed due to deduplication.

        Returns True if the alert should be suppressed.
        """
        now = time.time()

        # Clean expired entries
        last_time = self._last_alert_time.get(dedup_key)
        if last_time is not None and (now - last_time) > self.dedup_window:
            self._last_alert_time.pop(dedup_key, None)
            self._alert_counts.pop(dedup_key, None)
            last_time = None

        if last_time is None:
            return False

        count = self._alert_counts.get(dedup_key, 0)
        if count >= self.max_alerts_per_window:
            return True

        return False

    def _record_alert(self, dedup_key: str) -> None:
        """Record that an alert was sent for dedup tracking."""
        now = time.time()
        if dedup_key not in self._last_alert_time:
            self._last_alert_time[dedup_key] = now
            self._alert_counts[dedup_key] = 1
        else:
            self._alert_counts[dedup_key] = self._alert_counts.get(dedup_key, 0) + 1

    def _find_matching_threshold(
        self, metric_type: AlertMetricType, value: float
    ) -> Optional[AlertThreshold]:
        """Find the highest-severity threshold breached for a metric.

        Thresholds are evaluated in priority order (critical first).

        Args:
            metric_type: The metric type to check.
            value: The observed metric value.

        Returns:
            The highest-severity breached AlertThreshold, or None.
        """
        severity_order = [
            AlertSeverity.CRITICAL,
            AlertSeverity.MAJOR,
            AlertSeverity.MINOR,
            AlertSeverity.WARNING,
        ]

        for severity in severity_order:
            for threshold in self.thresholds:
                if threshold.metric != metric_type:
                    continue
                if threshold.severity != severity:
                    continue

                breached = False
                if threshold.direction == "above" and value >= threshold.value:
                    breached = True
                elif threshold.direction == "below" and value <= threshold.value:
                    breached = True

                if breached:
                    return threshold

        return None

    async def evaluate(
        self,
        metric_type: AlertMetricType,
        value: float,
        source: str = "",
        call_id: str = "",
    ) -> Optional[Alert]:
        """Evaluate a metric value against thresholds and generate alerts.

        Args:
            metric_type: The type of metric being evaluated.
            value: The observed metric value.
            source: Source identifier (IP address, trunk name, etc.).
            call_id: Associated call ID if applicable.

        Returns:
            Generated Alert if a threshold was breached and alert is not
            deduplicated, None otherwise.
        """
        threshold = self._find_matching_threshold(metric_type, value)
        if threshold is None:
            # Check if we can resolve any active alerts for this metric/source
            self._try_resolve(metric_type, source)
            return None

        dedup_key = self._dedup_key(metric_type, threshold.severity, source)

        if self._is_deduplicated(dedup_key):
            logger.debug(
                "Alert deduplicated: %s %s from %s",
                metric_type.value, threshold.severity.value, source,
            )
            return None

        # Generate alert
        message = threshold.message.format(value=value)
        alert = Alert(
            alert_id=self._generate_alert_id(),
            metric_type=metric_type,
            severity=threshold.severity,
            message=message,
            metric_value=value,
            threshold_value=threshold.value,
            source=source,
            call_id=call_id,
        )

        # Record for dedup
        self._record_alert(dedup_key)

        # Store
        self._active_alerts[alert.alert_id] = alert
        self._alert_history.append(alert)

        logger.warning(
            "Alert %s [%s] %s: %s (value=%.2f, threshold=%.2f, source=%s)",
            alert.alert_id, alert.severity.value, alert.metric_type.value,
            alert.message, value, threshold.value, source,
        )

        # Dispatch to callbacks
        await self._dispatch(alert)

        return alert

    async def evaluate_quality_metrics(
        self,
        mos: Optional[float] = None,
        packet_loss_pct: Optional[float] = None,
        jitter_ms: Optional[float] = None,
        delay_ms: Optional[float] = None,
        source: str = "",
        call_id: str = "",
    ) -> list[Alert]:
        """Evaluate multiple quality metrics at once.

        Convenience method for evaluating all standard voice quality
        metrics in a single call.

        Args:
            mos: Mean Opinion Score (1.0-4.5).
            packet_loss_pct: Packet loss percentage.
            jitter_ms: Jitter in milliseconds.
            delay_ms: One-way delay in milliseconds.
            source: Source identifier.
            call_id: Call identifier.

        Returns:
            List of generated alerts (may be empty).
        """
        alerts: list[Alert] = []

        evaluations: list[tuple[AlertMetricType, Optional[float]]] = [
            (AlertMetricType.MOS, mos),
            (AlertMetricType.PACKET_LOSS, packet_loss_pct),
            (AlertMetricType.JITTER, jitter_ms),
            (AlertMetricType.DELAY, delay_ms),
        ]

        for metric_type, value in evaluations:
            if value is not None:
                alert = await self.evaluate(
                    metric_type=metric_type,
                    value=value,
                    source=source,
                    call_id=call_id,
                )
                if alert is not None:
                    alerts.append(alert)

        return alerts

    def _try_resolve(self, metric_type: AlertMetricType, source: str) -> None:
        """Attempt to resolve active alerts when metric returns to normal.

        Args:
            metric_type: The metric that is now within normal range.
            source: Source identifier.
        """
        now = time.time()
        to_resolve: list[str] = []

        for alert_id, alert in self._active_alerts.items():
            if (alert.metric_type == metric_type
                    and alert.source == source
                    and not alert.resolved):
                alert.resolved = True
                alert.resolved_at = now
                to_resolve.append(alert_id)
                logger.info(
                    "Alert %s resolved: %s for source %s",
                    alert_id, metric_type.value, source,
                )

        for alert_id in to_resolve:
            self._active_alerts.pop(alert_id, None)

    async def _dispatch(self, alert: Alert) -> None:
        """Dispatch alert to all registered callbacks.

        Errors in individual callbacks are logged but do not prevent
        delivery to other callbacks.
        """
        for callback in self._callbacks:
            try:
                await callback(alert)
            except Exception:
                logger.exception(
                    "Alert callback failed for alert %s", alert.alert_id
                )

    def acknowledge(self, alert_id: str) -> bool:
        """Acknowledge an active alert.

        Args:
            alert_id: The alert to acknowledge.

        Returns:
            True if the alert was found and acknowledged.
        """
        alert = self._active_alerts.get(alert_id)
        if alert is None:
            # Check history
            for hist_alert in reversed(self._alert_history):
                if hist_alert.alert_id == alert_id:
                    hist_alert.acknowledged = True
                    return True
            return False

        alert.acknowledged = True
        return True

    def resolve(self, alert_id: str) -> bool:
        """Manually resolve an alert.

        Args:
            alert_id: The alert to resolve.

        Returns:
            True if the alert was found and resolved.
        """
        alert = self._active_alerts.pop(alert_id, None)
        if alert is not None:
            alert.resolved = True
            alert.resolved_at = time.time()
            return True

        for hist_alert in reversed(self._alert_history):
            if hist_alert.alert_id == alert_id:
                hist_alert.resolved = True
                hist_alert.resolved_at = time.time()
                return True

        return False

    def get_active_alerts(
        self,
        severity: Optional[AlertSeverity] = None,
        metric_type: Optional[AlertMetricType] = None,
    ) -> list[Alert]:
        """Get all active (unresolved) alerts, optionally filtered.

        Args:
            severity: Filter by severity level.
            metric_type: Filter by metric type.

        Returns:
            List of active Alert objects.
        """
        alerts = list(self._active_alerts.values())

        if severity is not None:
            alerts = [a for a in alerts if a.severity == severity]
        if metric_type is not None:
            alerts = [a for a in alerts if a.metric_type == metric_type]

        return sorted(alerts, key=lambda a: a.timestamp, reverse=True)

    def get_alert_history(
        self,
        limit: int = 100,
        severity: Optional[AlertSeverity] = None,
        metric_type: Optional[AlertMetricType] = None,
    ) -> list[Alert]:
        """Get alert history, most recent first.

        Args:
            limit: Maximum number of alerts to return.
            severity: Filter by severity level.
            metric_type: Filter by metric type.

        Returns:
            List of Alert objects from history.
        """
        history = list(self._alert_history)

        if severity is not None:
            history = [a for a in history if a.severity == severity]
        if metric_type is not None:
            history = [a for a in history if a.metric_type == metric_type]

        return sorted(history, key=lambda a: a.timestamp, reverse=True)[:limit]

    def get_alert_summary(self) -> dict[str, Any]:
        """Get a summary of current alert status.

        Returns:
            Dictionary with alert counts by severity and metric type.
        """
        active = list(self._active_alerts.values())

        by_severity: dict[str, int] = {}
        by_metric: dict[str, int] = {}

        for alert in active:
            sev = alert.severity.value
            by_severity[sev] = by_severity.get(sev, 0) + 1
            met = alert.metric_type.value
            by_metric[met] = by_metric.get(met, 0) + 1

        return {
            "total_active": len(active),
            "total_history": len(self._alert_history),
            "by_severity": by_severity,
            "by_metric": by_metric,
        }

    def clear_history(self, older_than_seconds: Optional[float] = None) -> int:
        """Clear alert history.

        Args:
            older_than_seconds: If provided, only clear alerts older than
                this many seconds. If None, clear all history.

        Returns:
            Number of alerts cleared.
        """
        if older_than_seconds is None:
            count = len(self._alert_history)
            self._alert_history.clear()
            return count

        cutoff = time.time() - older_than_seconds
        original_len = len(self._alert_history)
        self._alert_history = [
            a for a in self._alert_history if a.timestamp >= cutoff
        ]
        return original_len - len(self._alert_history)
