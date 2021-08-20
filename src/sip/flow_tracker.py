"""
SIP Flow Tracker - SIP Dialog State Machine and Call Tracking
=============================================================

Tracks SIP dialogs through their lifecycle (INVITE -> 1xx -> 2xx -> ACK ->
BYE -> 200) and correlates RTP media streams with their SIP signaling
context. Measures call setup time (PDD), detects SIP failure patterns,
and categorizes call termination reasons.

SIP dialog tracking is essential for VoIP quality monitoring because it
provides the context needed to correlate RTCP quality reports with
specific call sessions, trunk groups, and endpoints.

Key Metrics:
    - Call Setup Time: Time from INVITE to first 180 Ringing or 200 OK
    - Post-Dial Delay (PDD): Time from INVITE to first alerting indication
    - Call Duration: Time from 200 OK to BYE
    - Failure Categorization: Maps SIP response codes to failure types

References:
    - RFC 3261 - SIP: Session Initiation Protocol
    - RFC 3665 - SIP Basic Call Flow Examples
    - RFC 6076 - Basic Telephony SIP End-to-End Performance Metrics

Author: Gopala Rao Kambidi
"""

from __future__ import annotations

import time
import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional

logger = logging.getLogger(__name__)


class SIPMethod(str, Enum):
    """SIP request methods relevant to call tracking."""
    INVITE = "INVITE"
    ACK = "ACK"
    BYE = "BYE"
    CANCEL = "CANCEL"
    REGISTER = "REGISTER"
    OPTIONS = "OPTIONS"
    PRACK = "PRACK"
    UPDATE = "UPDATE"
    REFER = "REFER"
    INFO = "INFO"


class DialogState(str, Enum):
    """SIP dialog state per RFC 3261 Section 12."""
    INIT = "init"              # INVITE sent, no response yet
    TRYING = "trying"          # 100 Trying received
    RINGING = "ringing"        # 180 Ringing received
    EARLY = "early"            # 183 Session Progress with SDP
    ANSWERED = "answered"      # 200 OK received
    CONFIRMED = "confirmed"    # ACK sent (dialog established)
    TERMINATING = "terminating"  # BYE sent or received
    TERMINATED = "terminated"  # Final response to BYE received
    FAILED = "failed"          # 4xx/5xx/6xx received
    CANCELLED = "cancelled"    # CANCEL processed


class FailureCategory(str, Enum):
    """Call failure categorization based on SIP response codes.

    These categories align with standard telecom call failure analysis
    frameworks used by NOC teams.
    """
    NONE = "none"                      # Call succeeded
    USER_BUSY = "user_busy"            # 486 Busy Here
    NO_ANSWER = "no_answer"            # 408 Timeout / 480 Temporarily Unavailable
    USER_NOT_FOUND = "user_not_found"  # 404 Not Found
    REJECTED = "rejected"              # 403 Forbidden / 603 Decline
    NETWORK_FAILURE = "network_failure"  # 500-599 Server errors
    SERVICE_UNAVAILABLE = "service_unavailable"  # 503 Service Unavailable
    DESTINATION_UNREACHABLE = "destination_unreachable"  # 604 Does Not Exist
    CANCELLED = "cancelled"            # CANCEL received
    NORMAL_CLEARING = "normal_clearing"  # BYE (normal call end)
    CODEC_MISMATCH = "codec_mismatch"  # 488 Not Acceptable Here
    AUTHENTICATION_FAILURE = "auth_failure"  # 401/407 Authentication Required
    REDIRECT = "redirect"              # 3xx Redirect


def categorize_sip_response(status_code: int) -> FailureCategory:
    """Map a SIP response code to a failure category.

    Args:
        status_code: SIP response status code (100-699).

    Returns:
        FailureCategory classification.
    """
    if 200 <= status_code < 300:
        return FailureCategory.NONE
    if 300 <= status_code < 400:
        return FailureCategory.REDIRECT

    mapping: dict[int, FailureCategory] = {
        401: FailureCategory.AUTHENTICATION_FAILURE,
        403: FailureCategory.REJECTED,
        404: FailureCategory.USER_NOT_FOUND,
        407: FailureCategory.AUTHENTICATION_FAILURE,
        408: FailureCategory.NO_ANSWER,
        480: FailureCategory.NO_ANSWER,
        486: FailureCategory.USER_BUSY,
        487: FailureCategory.CANCELLED,
        488: FailureCategory.CODEC_MISMATCH,
        500: FailureCategory.NETWORK_FAILURE,
        502: FailureCategory.NETWORK_FAILURE,
        503: FailureCategory.SERVICE_UNAVAILABLE,
        504: FailureCategory.NETWORK_FAILURE,
        600: FailureCategory.USER_BUSY,
        603: FailureCategory.REJECTED,
        604: FailureCategory.DESTINATION_UNREACHABLE,
    }

    if status_code in mapping:
        return mapping[status_code]

    if 400 <= status_code < 500:
        return FailureCategory.REJECTED
    if 500 <= status_code < 600:
        return FailureCategory.NETWORK_FAILURE
    if 600 <= status_code < 700:
        return FailureCategory.REJECTED

    return FailureCategory.NETWORK_FAILURE


@dataclass
class SIPDialog:
    """A tracked SIP dialog (call session).

    Attributes:
        call_id: SIP Call-ID header value.
        from_uri: SIP From header URI.
        to_uri: SIP To header URI.
        from_tag: From header tag parameter.
        to_tag: To header tag parameter.
        state: Current dialog state.
        invite_time: Timestamp of initial INVITE.
        trying_time: Timestamp of 100 Trying.
        ringing_time: Timestamp of first 180 Ringing.
        early_media_time: Timestamp of 183 Session Progress.
        answer_time: Timestamp of 200 OK.
        ack_time: Timestamp of ACK.
        bye_time: Timestamp of BYE.
        end_time: Timestamp when dialog fully terminated.
        final_response_code: Final SIP response code.
        failure_category: Categorized failure reason.
        codec: Negotiated codec from SDP.
        rtp_ssrc: SSRC of the media stream.
        source_ip: Source IP of the INVITE sender.
        destination_ip: Destination IP.
        call_setup_time_ms: Time from INVITE to 200 OK in ms.
        pdd_ms: Post-Dial Delay (INVITE to first alerting) in ms.
        call_duration_seconds: Duration of established call in seconds.
        quality_samples: List of MOS samples during the call.
    """
    call_id: str
    from_uri: str = ""
    to_uri: str = ""
    from_tag: str = ""
    to_tag: str = ""
    state: DialogState = DialogState.INIT
    invite_time: float = 0.0
    trying_time: float = 0.0
    ringing_time: float = 0.0
    early_media_time: float = 0.0
    answer_time: float = 0.0
    ack_time: float = 0.0
    bye_time: float = 0.0
    end_time: float = 0.0
    final_response_code: int = 0
    failure_category: FailureCategory = FailureCategory.NONE
    codec: str = ""
    rtp_ssrc: int = 0
    source_ip: str = ""
    destination_ip: str = ""
    call_setup_time_ms: float = 0.0
    pdd_ms: float = 0.0
    call_duration_seconds: float = 0.0
    quality_samples: list[float] = field(default_factory=list)

    @property
    def is_active(self) -> bool:
        """Whether the dialog is still active (not terminated/failed)."""
        return self.state not in (
            DialogState.TERMINATED, DialogState.FAILED, DialogState.CANCELLED
        )

    @property
    def is_answered(self) -> bool:
        """Whether the call was answered (200 OK received)."""
        return self.answer_time > 0

    @property
    def average_mos(self) -> float:
        """Average MOS across all samples during the call."""
        if not self.quality_samples:
            return 0.0
        return sum(self.quality_samples) / len(self.quality_samples)

    @property
    def min_mos(self) -> float:
        """Minimum MOS observed during the call."""
        if not self.quality_samples:
            return 0.0
        return min(self.quality_samples)

    def to_dict(self) -> dict[str, Any]:
        """Serialize dialog to dictionary for API responses."""
        return {
            "call_id": self.call_id,
            "from_uri": self.from_uri,
            "to_uri": self.to_uri,
            "state": self.state.value,
            "source_ip": self.source_ip,
            "destination_ip": self.destination_ip,
            "codec": self.codec,
            "invite_time": self.invite_time,
            "answer_time": self.answer_time if self.answer_time > 0 else None,
            "end_time": self.end_time if self.end_time > 0 else None,
            "final_response_code": self.final_response_code,
            "failure_category": self.failure_category.value,
            "call_setup_time_ms": round(self.call_setup_time_ms, 2),
            "pdd_ms": round(self.pdd_ms, 2),
            "call_duration_seconds": round(self.call_duration_seconds, 2),
            "average_mos": round(self.average_mos, 2),
            "min_mos": round(self.min_mos, 2),
            "quality_samples_count": len(self.quality_samples),
        }


class SIPFlowTracker:
    """SIP dialog tracker and call flow state machine.

    Maintains the state of all SIP dialogs in progress, processes SIP
    events (requests and responses), and tracks call timing metrics.

    Example:
        tracker = SIPFlowTracker()

        # Process SIP messages in sequence
        tracker.process_request(
            call_id="abc123@host",
            method=SIPMethod.INVITE,
            from_uri="sip:alice@example.com",
            to_uri="sip:bob@example.com",
            source_ip="10.0.1.1",
            destination_ip="10.0.2.1",
        )

        tracker.process_response(
            call_id="abc123@host",
            status_code=180,
            method=SIPMethod.INVITE,
        )

        tracker.process_response(
            call_id="abc123@host",
            status_code=200,
            method=SIPMethod.INVITE,
            codec="G.711",
        )

        # Get call metrics
        dialog = tracker.get_dialog("abc123@host")
        print(f"PDD: {dialog.pdd_ms}ms, Setup: {dialog.call_setup_time_ms}ms")
    """

    def __init__(
        self,
        dialog_timeout_seconds: float = 300.0,
        max_concurrent_calls: int = 10000,
    ) -> None:
        """Initialize the SIP flow tracker.

        Args:
            dialog_timeout_seconds: Timeout for incomplete dialogs. Dialogs
                that don't complete within this time are marked as failed.
            max_concurrent_calls: Maximum number of concurrent dialogs to
                track. Oldest dialogs are evicted when limit is reached.
        """
        self.dialog_timeout = dialog_timeout_seconds
        self.max_concurrent = max_concurrent_calls
        self._dialogs: dict[str, SIPDialog] = {}
        self._completed_dialogs: list[SIPDialog] = []

    def process_request(
        self,
        call_id: str,
        method: SIPMethod | str,
        from_uri: str = "",
        to_uri: str = "",
        from_tag: str = "",
        to_tag: str = "",
        source_ip: str = "",
        destination_ip: str = "",
        codec: str = "",
        timestamp: Optional[float] = None,
    ) -> SIPDialog:
        """Process an incoming SIP request.

        Args:
            call_id: SIP Call-ID header.
            method: SIP request method.
            from_uri: From header URI.
            to_uri: To header URI.
            from_tag: From header tag parameter.
            to_tag: To header tag parameter.
            source_ip: Source IP address.
            destination_ip: Destination IP address.
            codec: Codec from SDP if present.
            timestamp: Message timestamp. Uses current time if None.

        Returns:
            The SIPDialog being tracked.
        """
        ts = timestamp or time.time()
        method_str = method if isinstance(method, str) else method.value

        if method_str == SIPMethod.INVITE.value:
            return self._process_invite(
                call_id, from_uri, to_uri, from_tag, source_ip,
                destination_ip, codec, ts
            )
        elif method_str == SIPMethod.ACK.value:
            return self._process_ack(call_id, ts)
        elif method_str == SIPMethod.BYE.value:
            return self._process_bye(call_id, ts)
        elif method_str == SIPMethod.CANCEL.value:
            return self._process_cancel(call_id, ts)
        else:
            # Other methods don't affect dialog state tracking
            dialog = self._dialogs.get(call_id)
            if dialog is None:
                dialog = SIPDialog(call_id=call_id)
                self._dialogs[call_id] = dialog
            return dialog

    def _process_invite(
        self,
        call_id: str,
        from_uri: str,
        to_uri: str,
        from_tag: str,
        source_ip: str,
        destination_ip: str,
        codec: str,
        ts: float,
    ) -> SIPDialog:
        """Process an INVITE request - start of a new dialog."""
        # Evict oldest if at capacity
        if len(self._dialogs) >= self.max_concurrent and call_id not in self._dialogs:
            self._evict_oldest()

        dialog = SIPDialog(
            call_id=call_id,
            from_uri=from_uri,
            to_uri=to_uri,
            from_tag=from_tag,
            state=DialogState.INIT,
            invite_time=ts,
            source_ip=source_ip,
            destination_ip=destination_ip,
            codec=codec,
        )
        self._dialogs[call_id] = dialog

        logger.debug(
            "New dialog %s: %s -> %s",
            call_id, from_uri, to_uri,
        )
        return dialog

    def _process_ack(self, call_id: str, ts: float) -> SIPDialog:
        """Process ACK - confirms dialog establishment."""
        dialog = self._dialogs.get(call_id)
        if dialog is None:
            dialog = SIPDialog(call_id=call_id)
            self._dialogs[call_id] = dialog

        dialog.ack_time = ts
        if dialog.state == DialogState.ANSWERED:
            dialog.state = DialogState.CONFIRMED

        return dialog

    def _process_bye(self, call_id: str, ts: float) -> SIPDialog:
        """Process BYE - initiates dialog termination."""
        dialog = self._dialogs.get(call_id)
        if dialog is None:
            dialog = SIPDialog(call_id=call_id)
            self._dialogs[call_id] = dialog

        dialog.bye_time = ts
        dialog.state = DialogState.TERMINATING
        dialog.failure_category = FailureCategory.NORMAL_CLEARING

        # Calculate call duration
        if dialog.answer_time > 0:
            dialog.call_duration_seconds = ts - dialog.answer_time

        return dialog

    def _process_cancel(self, call_id: str, ts: float) -> SIPDialog:
        """Process CANCEL - cancels a pending INVITE."""
        dialog = self._dialogs.get(call_id)
        if dialog is None:
            dialog = SIPDialog(call_id=call_id)
            self._dialogs[call_id] = dialog

        dialog.state = DialogState.CANCELLED
        dialog.end_time = ts
        dialog.failure_category = FailureCategory.CANCELLED
        dialog.final_response_code = 487

        self._finalize_dialog(call_id)
        return dialog

    def process_response(
        self,
        call_id: str,
        status_code: int,
        method: SIPMethod | str = SIPMethod.INVITE,
        to_tag: str = "",
        codec: str = "",
        rtp_ssrc: int = 0,
        timestamp: Optional[float] = None,
    ) -> SIPDialog:
        """Process a SIP response.

        Args:
            call_id: SIP Call-ID header.
            status_code: SIP response status code.
            method: The method this response is for.
            to_tag: To header tag parameter.
            codec: Negotiated codec from SDP in response.
            rtp_ssrc: RTP SSRC from SDP.
            timestamp: Response timestamp. Uses current time if None.

        Returns:
            The SIPDialog being tracked.
        """
        ts = timestamp or time.time()
        method_str = method if isinstance(method, str) else method.value

        dialog = self._dialogs.get(call_id)
        if dialog is None:
            dialog = SIPDialog(call_id=call_id, invite_time=ts)
            self._dialogs[call_id] = dialog

        if to_tag:
            dialog.to_tag = to_tag
        if codec:
            dialog.codec = codec
        if rtp_ssrc:
            dialog.rtp_ssrc = rtp_ssrc

        if method_str == SIPMethod.INVITE.value:
            return self._process_invite_response(dialog, status_code, ts)
        elif method_str == SIPMethod.BYE.value:
            return self._process_bye_response(dialog, status_code, ts)
        else:
            return dialog

    def _process_invite_response(
        self, dialog: SIPDialog, status_code: int, ts: float
    ) -> SIPDialog:
        """Process a response to an INVITE request."""
        # 1xx Provisional responses
        if status_code == 100:
            if dialog.state == DialogState.INIT:
                dialog.state = DialogState.TRYING
                dialog.trying_time = ts
            return dialog

        if status_code == 180 or status_code == 183:
            if dialog.ringing_time == 0:
                dialog.ringing_time = ts
                # PDD = time from INVITE to first alerting indication
                if dialog.invite_time > 0:
                    dialog.pdd_ms = (ts - dialog.invite_time) * 1000.0

            if status_code == 180:
                dialog.state = DialogState.RINGING
            elif status_code == 183:
                dialog.state = DialogState.EARLY
                dialog.early_media_time = ts

            return dialog

        if 100 < status_code < 200:
            # Other provisional responses
            return dialog

        # 2xx Success
        if 200 <= status_code < 300:
            dialog.answer_time = ts
            dialog.state = DialogState.ANSWERED
            dialog.final_response_code = status_code
            dialog.failure_category = FailureCategory.NONE

            if dialog.invite_time > 0:
                dialog.call_setup_time_ms = (ts - dialog.invite_time) * 1000.0
                # If no ringing was received, PDD = setup time
                if dialog.pdd_ms == 0:
                    dialog.pdd_ms = dialog.call_setup_time_ms

            logger.debug(
                "Dialog %s answered: setup=%.0fms, pdd=%.0fms",
                dialog.call_id, dialog.call_setup_time_ms, dialog.pdd_ms,
            )
            return dialog

        # 3xx-6xx Final error responses
        dialog.final_response_code = status_code
        dialog.failure_category = categorize_sip_response(status_code)
        dialog.state = DialogState.FAILED
        dialog.end_time = ts

        logger.debug(
            "Dialog %s failed: %d (%s)",
            dialog.call_id, status_code, dialog.failure_category.value,
        )

        self._finalize_dialog(dialog.call_id)
        return dialog

    def _process_bye_response(
        self, dialog: SIPDialog, status_code: int, ts: float
    ) -> SIPDialog:
        """Process a response to BYE."""
        if 200 <= status_code < 300:
            dialog.state = DialogState.TERMINATED
            dialog.end_time = ts
            dialog.final_response_code = status_code

            if dialog.answer_time > 0 and dialog.call_duration_seconds == 0:
                dialog.call_duration_seconds = ts - dialog.answer_time

            self._finalize_dialog(dialog.call_id)

        return dialog

    def _finalize_dialog(self, call_id: str) -> None:
        """Move a completed dialog from active to completed storage."""
        dialog = self._dialogs.pop(call_id, None)
        if dialog is not None:
            self._completed_dialogs.append(dialog)

            # Limit completed dialog history
            if len(self._completed_dialogs) > self.max_concurrent:
                self._completed_dialogs = self._completed_dialogs[
                    -self.max_concurrent:
                ]

    def _evict_oldest(self) -> None:
        """Evict the oldest dialog to make room for new ones."""
        if not self._dialogs:
            return

        oldest_id = min(
            self._dialogs,
            key=lambda k: self._dialogs[k].invite_time,
        )
        dialog = self._dialogs[oldest_id]
        dialog.state = DialogState.FAILED
        dialog.failure_category = FailureCategory.NETWORK_FAILURE
        dialog.end_time = time.time()
        self._finalize_dialog(oldest_id)

    def add_quality_sample(self, call_id: str, mos: float) -> None:
        """Add a MOS quality sample to an active dialog.

        Args:
            call_id: SIP Call-ID.
            mos: MOS score (1.0-4.5).
        """
        dialog = self._dialogs.get(call_id)
        if dialog is not None:
            dialog.quality_samples.append(mos)

    def set_codec(self, call_id: str, codec: str) -> None:
        """Update the codec for an active dialog.

        Args:
            call_id: SIP Call-ID.
            codec: Codec name from SDP negotiation.
        """
        dialog = self._dialogs.get(call_id)
        if dialog is not None:
            dialog.codec = codec

    def set_rtp_ssrc(self, call_id: str, ssrc: int) -> None:
        """Associate an RTP SSRC with a dialog.

        Args:
            call_id: SIP Call-ID.
            ssrc: RTP synchronization source identifier.
        """
        dialog = self._dialogs.get(call_id)
        if dialog is not None:
            dialog.rtp_ssrc = ssrc

    def get_dialog(self, call_id: str) -> Optional[SIPDialog]:
        """Get a dialog by Call-ID.

        Searches both active and completed dialogs.

        Args:
            call_id: SIP Call-ID.

        Returns:
            SIPDialog if found, None otherwise.
        """
        dialog = self._dialogs.get(call_id)
        if dialog is not None:
            return dialog

        for completed in reversed(self._completed_dialogs):
            if completed.call_id == call_id:
                return completed

        return None

    def get_active_dialogs(self) -> list[SIPDialog]:
        """Get all active (in-progress) dialogs.

        Returns:
            List of active SIPDialog objects.
        """
        return list(self._dialogs.values())

    def get_completed_dialogs(
        self, limit: int = 100
    ) -> list[SIPDialog]:
        """Get recently completed dialogs.

        Args:
            limit: Maximum number of dialogs to return.

        Returns:
            List of completed SIPDialog objects, most recent first.
        """
        return list(reversed(self._completed_dialogs[-limit:]))

    def get_dialog_by_ssrc(self, ssrc: int) -> Optional[SIPDialog]:
        """Find a dialog by its RTP SSRC.

        Args:
            ssrc: RTP SSRC to search for.

        Returns:
            Matching SIPDialog or None.
        """
        for dialog in self._dialogs.values():
            if dialog.rtp_ssrc == ssrc:
                return dialog
        return None

    def cleanup_stale_dialogs(self) -> list[SIPDialog]:
        """Clean up dialogs that have exceeded the timeout.

        Returns:
            List of dialogs that were timed out.
        """
        now = time.time()
        stale: list[str] = []

        for call_id, dialog in self._dialogs.items():
            if dialog.is_active and (now - dialog.invite_time) > self.dialog_timeout:
                dialog.state = DialogState.FAILED
                dialog.failure_category = FailureCategory.NO_ANSWER
                dialog.end_time = now
                dialog.final_response_code = 408
                stale.append(call_id)

        timed_out: list[SIPDialog] = []
        for call_id in stale:
            dialog = self._dialogs.get(call_id)
            if dialog:
                timed_out.append(dialog)
            self._finalize_dialog(call_id)

        if timed_out:
            logger.info("Cleaned up %d stale dialogs", len(timed_out))

        return timed_out

    def get_active_count(self) -> int:
        """Get the number of currently active dialogs."""
        return len(self._dialogs)

    def get_summary(self) -> dict[str, Any]:
        """Get a summary of dialog tracking state.

        Returns:
            Dictionary with dialog counts and statistics.
        """
        active = list(self._dialogs.values())
        completed = self._completed_dialogs

        answered_completed = [d for d in completed if d.is_answered]
        failed_completed = [d for d in completed if d.failure_category != FailureCategory.NONE
                           and d.failure_category != FailureCategory.NORMAL_CLEARING]

        avg_setup = 0.0
        if answered_completed:
            avg_setup = sum(
                d.call_setup_time_ms for d in answered_completed
            ) / len(answered_completed)

        avg_duration = 0.0
        if answered_completed:
            avg_duration = sum(
                d.call_duration_seconds for d in answered_completed
            ) / len(answered_completed)

        # Failure breakdown
        failure_counts: dict[str, int] = {}
        for d in failed_completed:
            cat = d.failure_category.value
            failure_counts[cat] = failure_counts.get(cat, 0) + 1

        return {
            "active_calls": len(active),
            "completed_calls": len(completed),
            "answered_calls": len(answered_completed),
            "failed_calls": len(failed_completed),
            "avg_setup_time_ms": round(avg_setup, 2),
            "avg_duration_seconds": round(avg_duration, 2),
            "failure_breakdown": failure_counts,
        }
