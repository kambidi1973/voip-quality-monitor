"""
MOS Calculator - ITU-T G.107 E-Model Implementation
====================================================

Implements the ITU-T G.107 E-model for computing the R-factor and deriving
Mean Opinion Score (MOS) for VoIP calls. This is the standard computational
model used by telecom operators worldwide for voice quality assessment.

The E-model computes the transmission rating factor R as:
    R = Ro - Is - Id - Ie_eff + A

Where:
    Ro  = Basic signal-to-noise ratio (default 93.2)
    Is  = Simultaneous impairment factor (signal-to-noise impairments)
    Id  = Delay impairment factor
    Ie_eff = Effective equipment impairment factor (codec + packet loss)
    A   = Advantage factor (expectation adjustment)

References:
    - ITU-T G.107 (06/2015) - The E-model
    - ITU-T G.113 Appendix I - Codec impairment factors
    - ITU-T G.114 - One-way transmission time limits
    - RFC 3611 - RTP Control Protocol Extended Reports (RTCP XR)

Author: Gopala Rao Kambidi
"""

from __future__ import annotations

import math
import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

logger = logging.getLogger(__name__)


class CodecType(str, Enum):
    """Supported voice codecs with their standard designations."""
    G711 = "G.711"
    G729 = "G.729"
    G722 = "G.722"
    G726_32 = "G.726-32"
    OPUS = "Opus"
    AMR_NB = "AMR-NB"
    AMR_WB = "AMR-WB"
    ILBC = "iLBC"


@dataclass(frozen=True)
class CodecProfile:
    """Codec impairment profile per ITU-T G.113 Appendix I.

    Attributes:
        name: Codec identifier string.
        ie: Equipment impairment factor (Ie) - represents the intrinsic
            quality degradation introduced by the codec itself, independent
            of packet loss. Values from ITU-T G.113 Table I.1.
        bpl: Packet-loss robustness factor (Bpl) - characterizes how
            resistant the codec is to random packet loss. Higher values
            mean the codec degrades more gracefully under loss.
        bitrate_kbps: Nominal codec bitrate in kbps.
        frame_size_ms: Codec frame size in milliseconds.
        wideband: Whether the codec supports wideband (>4kHz) audio.
    """
    name: str
    ie: float
    bpl: float
    bitrate_kbps: float
    frame_size_ms: float = 20.0
    wideband: bool = False


# ITU-T G.113 Appendix I - Default codec impairment values
CODEC_PROFILES: dict[str, CodecProfile] = {
    CodecType.G711: CodecProfile(
        name="G.711", ie=0.0, bpl=25.1, bitrate_kbps=64.0,
        frame_size_ms=20.0, wideband=False,
    ),
    CodecType.G729: CodecProfile(
        name="G.729", ie=11.0, bpl=19.0, bitrate_kbps=8.0,
        frame_size_ms=10.0, wideband=False,
    ),
    CodecType.G722: CodecProfile(
        name="G.722", ie=0.0, bpl=25.1, bitrate_kbps=64.0,
        frame_size_ms=20.0, wideband=True,
    ),
    CodecType.G726_32: CodecProfile(
        name="G.726-32", ie=7.0, bpl=23.0, bitrate_kbps=32.0,
        frame_size_ms=20.0, wideband=False,
    ),
    CodecType.OPUS: CodecProfile(
        name="Opus", ie=0.0, bpl=25.1, bitrate_kbps=32.0,
        frame_size_ms=20.0, wideband=True,
    ),
    CodecType.AMR_NB: CodecProfile(
        name="AMR-NB", ie=5.0, bpl=10.0, bitrate_kbps=12.2,
        frame_size_ms=20.0, wideband=False,
    ),
    CodecType.AMR_WB: CodecProfile(
        name="AMR-WB", ie=0.0, bpl=14.0, bitrate_kbps=23.85,
        frame_size_ms=20.0, wideband=True,
    ),
    CodecType.ILBC: CodecProfile(
        name="iLBC", ie=11.0, bpl=17.0, bitrate_kbps=15.2,
        frame_size_ms=30.0, wideband=False,
    ),
}


@dataclass
class QualityMetrics:
    """Complete quality assessment output.

    Attributes:
        r_factor: Transmission rating factor (0-100, higher is better).
        mos: Mean Opinion Score (1.0-4.5 scale).
        r_factor_components: Breakdown of R-factor into its components.
        quality_category: Human-readable quality category.
        codec: Codec used for the assessment.
        packet_loss_pct: Packet loss percentage used.
        jitter_ms: Jitter value used in ms.
        delay_ms: One-way delay used in ms.
    """
    r_factor: float
    mos: float
    r_factor_components: dict[str, float] = field(default_factory=dict)
    quality_category: str = ""
    codec: str = ""
    packet_loss_pct: float = 0.0
    jitter_ms: float = 0.0
    delay_ms: float = 0.0

    def __post_init__(self) -> None:
        self.quality_category = self._categorize()

    def _categorize(self) -> str:
        """Categorize quality per ITU-T G.107 R-factor ranges."""
        if self.r_factor >= 90:
            return "Excellent"
        elif self.r_factor >= 80:
            return "Good"
        elif self.r_factor >= 70:
            return "Fair"
        elif self.r_factor >= 60:
            return "Poor"
        elif self.r_factor >= 50:
            return "Bad"
        else:
            return "Very Bad"


class MOSCalculator:
    """ITU-T G.107 E-Model calculator for VoIP quality assessment.

    The E-model is the primary computational model recommended by the ITU
    for narrowband (300-3400 Hz) and wideband (50-7000 Hz) telephony
    planning. It produces a scalar quality rating (R-factor) that can be
    mapped to a user-perceived MOS score.

    This implementation covers:
    - Basic signal-to-noise ratio (Ro = 93.2 per G.107)
    - Simultaneous impairment (Is) from quantization noise
    - Delay impairment (Id) from one-way and round-trip delay
    - Effective equipment impairment (Ie_eff) from codec + packet loss
    - Advantage factor (A) for user expectation adjustment

    Example:
        calculator = MOSCalculator()
        result = calculator.calculate(
            codec=CodecType.G711,
            packet_loss_pct=1.5,
            jitter_ms=25.0,
            one_way_delay_ms=120.0,
        )
        print(f"MOS: {result.mos:.2f}, R-Factor: {result.r_factor:.1f}")
    """

    # ITU-T G.107 default parameters
    RO_DEFAULT: float = 93.2  # Basic signal-to-noise ratio

    def __init__(
        self,
        advantage_factor: float = 0.0,
        custom_codec_profiles: Optional[dict[str, CodecProfile]] = None,
    ) -> None:
        """Initialize the MOS calculator.

        Args:
            advantage_factor: The A factor in the E-model (0-20).
                0 = conventional wireline (PSTN expectation)
                5 = multi-hop VoIP or mobility
                10 = long-distance / satellite
                20 = very low user expectation
            custom_codec_profiles: Optional override for codec impairment
                profiles. Merged with defaults (custom takes precedence).
        """
        if not 0 <= advantage_factor <= 20:
            raise ValueError(f"Advantage factor must be 0-20, got {advantage_factor}")

        self.advantage_factor = advantage_factor
        self.codec_profiles = dict(CODEC_PROFILES)
        if custom_codec_profiles:
            self.codec_profiles.update(custom_codec_profiles)

    def calculate(
        self,
        codec: CodecType | str = CodecType.G711,
        packet_loss_pct: float = 0.0,
        jitter_ms: float = 0.0,
        one_way_delay_ms: float = 0.0,
        round_trip_delay_ms: Optional[float] = None,
        burst_ratio: float = 1.0,
        jitter_buffer_size_ms: float = 60.0,
    ) -> QualityMetrics:
        """Calculate MOS and R-factor using the ITU-T G.107 E-model.

        Args:
            codec: Voice codec being used.
            packet_loss_pct: Observed packet loss percentage (0-100).
            jitter_ms: Measured jitter (inter-arrival variation) in ms.
            one_way_delay_ms: One-way network delay in ms. If not provided,
                derived from round_trip_delay_ms / 2.
            round_trip_delay_ms: Round-trip delay in ms. Used if
                one_way_delay_ms is 0.
            burst_ratio: Ratio of burst loss to random loss (1.0 = random).
                Values >1 indicate bursty loss patterns which are more
                damaging to voice quality.
            jitter_buffer_size_ms: Size of the jitter buffer in ms.
                Affects effective delay and packet loss.

        Returns:
            QualityMetrics with R-factor, MOS, and component breakdown.
        """
        # Resolve codec profile
        codec_key = codec if isinstance(codec, str) else codec.value
        # Try exact match, then case-insensitive
        profile = self.codec_profiles.get(codec_key)
        if profile is None:
            for key, prof in self.codec_profiles.items():
                if isinstance(key, str) and key.lower() == codec_key.lower():
                    profile = prof
                    break
                if hasattr(key, 'value') and key.value.lower() == codec_key.lower():
                    profile = prof
                    break
        if profile is None:
            logger.warning("Unknown codec '%s', falling back to G.711", codec_key)
            profile = self.codec_profiles[CodecType.G711]

        # Resolve delays
        if one_way_delay_ms <= 0 and round_trip_delay_ms and round_trip_delay_ms > 0:
            one_way_delay_ms = round_trip_delay_ms / 2.0

        # Clamp packet loss
        packet_loss_pct = max(0.0, min(100.0, packet_loss_pct))
        jitter_ms = max(0.0, jitter_ms)

        # Calculate effective delay including jitter buffer contribution
        effective_delay_ms = self._compute_effective_delay(
            one_way_delay_ms, jitter_ms, jitter_buffer_size_ms
        )

        # Calculate effective packet loss including jitter buffer discard
        effective_loss_pct = self._compute_effective_loss(
            packet_loss_pct, jitter_ms, jitter_buffer_size_ms
        )

        # --- E-model computation ---
        # Ro: Basic signal-to-noise ratio (Section 7.2 of G.107)
        ro = self.RO_DEFAULT

        # Is: Simultaneous impairment factor (Section 7.3)
        # For typical VoIP, Is accounts for quantization distortion
        # With modern codecs, this is relatively small
        is_factor = self._compute_is(profile)

        # Id: Delay impairment factor (Section 7.4)
        id_factor = self._compute_id(effective_delay_ms)

        # Ie_eff: Effective equipment impairment (Section 7.5)
        ie_eff = self._compute_ie_eff(profile, effective_loss_pct, burst_ratio)

        # A: Advantage factor
        a_factor = self.advantage_factor

        # R = Ro - Is - Id - Ie_eff + A
        r_factor = ro - is_factor - id_factor - ie_eff + a_factor

        # Clamp R to valid range [0, 100]
        r_factor = max(0.0, min(100.0, r_factor))

        # Convert R-factor to MOS
        mos = self.r_factor_to_mos(r_factor)

        return QualityMetrics(
            r_factor=round(r_factor, 2),
            mos=round(mos, 2),
            r_factor_components={
                "Ro": round(ro, 2),
                "Is": round(is_factor, 2),
                "Id": round(id_factor, 2),
                "Ie_eff": round(ie_eff, 2),
                "A": round(a_factor, 2),
            },
            codec=profile.name,
            packet_loss_pct=round(effective_loss_pct, 3),
            jitter_ms=round(jitter_ms, 2),
            delay_ms=round(effective_delay_ms, 2),
        )

    def _compute_is(self, profile: CodecProfile) -> float:
        """Compute simultaneous impairment factor Is.

        For narrowband codecs, Is includes the effect of quantization noise
        and loudness rating. For the E-model simplified computation used in
        VoIP monitoring, we use a fixed value that represents typical
        conditions with modern equipment.

        Per G.107 Section 7.3, Is = Iolr + Ist + Iq where:
        - Iolr = OLR-dependent impairment (Overall Loudness Rating)
        - Ist = non-optimum side-tone impairment
        - Iq = quantization distortion impairment

        For standard IP telephony deployments, Is ~ 1.41
        """
        # Standard VoIP with proper gain planning
        return 1.41

    def _compute_id(self, delay_ms: float) -> float:
        """Compute delay impairment factor Id per ITU-T G.107 Section 7.4.

        Id = Idte + Idle + Idd where:
        - Idte = talker echo impairment (dominant in telephony)
        - Idle = listener echo impairment
        - Idd = too-long-delay impairment (absolute delay)

        The delay impairment has two components:
        1. Echo-related: becomes significant above ~25ms one-way delay
        2. Absolute delay: conversational difficulty above ~150ms one-way

        Args:
            delay_ms: Effective one-way delay in milliseconds.

        Returns:
            Delay impairment factor Id.
        """
        if delay_ms <= 0:
            return 0.0

        # Idte: Talker echo impairment
        # Assumes TELR (Talker Echo Loudness Rating) = 65 dB (typical with
        # echo cancellers). With good echo cancellation, Idte is small.
        # Simplified from G.107 Eq. 7-21 through 7-24
        ta = delay_ms  # absolute one-way delay
        telr = 65.0  # Talker Echo Loudness Rating in dB

        # Ro_e term for echo (simplified)
        roe = -1.5 * (telr - 21.0)
        # Re term
        re = 80.0 + 2.5 * (self._compute_terv(telr) - 14.0)

        if ta <= 0:
            idte = 0.0
        else:
            # Simplified Idte computation
            # For well-managed VoIP with echo cancellers (TELR >= 55 dB),
            # Idte is typically < 2 for delays under 200ms
            x = math.log(ta / 100.0) if ta > 0 else 0
            idte_raw = ((roe - re) / 2.0 + math.sqrt(
                ((roe - re) / 2.0) ** 2 + 100.0
            ) - 1.0) * (1.0 - math.exp(-ta))
            idte = max(0.0, min(idte_raw, 30.0))

        # Idle: Listener echo (negligible with echo cancellers)
        idle = 0.0

        # Idd: Absolute delay impairment
        # Per G.107, Idd becomes noticeable above 100ms one-way
        # and conversation becomes difficult above 250ms
        if ta <= 100.0:
            idd = 0.0
        else:
            # G.107 equation for Idd (Section 7.4)
            x = (math.log(ta / 100.0)) / math.log(2)
            idd = 25.0 * ((1.0 + x ** 6.0) ** (1.0 / 6.0) - 3.0 * (
                1.0 + (x / 3.0) ** 6.0
            ) ** (1.0 / 6.0) + 2.0)
            idd = max(0.0, idd)

        return idte + idle + idd

    def _compute_terv(self, telr: float) -> float:
        """Compute TERV (Talker Echo Reference Value) from TELR.

        This is a helper for the echo impairment calculation.
        Based on G.107 intermediate computation.
        """
        # Simplified TERV lookup/computation
        if telr >= 65:
            return 14.0 + 0.01 * (telr - 65.0)
        elif telr >= 40:
            return 14.0 - 0.1 * (65.0 - telr)
        else:
            return 14.0 - 0.1 * 25.0 - 0.2 * (40.0 - telr)

    def _compute_ie_eff(
        self, profile: CodecProfile, loss_pct: float, burst_ratio: float
    ) -> float:
        """Compute effective equipment impairment factor Ie_eff.

        Per ITU-T G.107 Section 7.5 and G.113:
            Ie_eff = Ie + (95 - Ie) * Ppl / (Ppl + Bpl)

        Where:
            Ie = Equipment impairment factor at zero loss
            Ppl = Packet loss probability (%)
            Bpl = Packet loss robustness factor

        For bursty loss (burst_ratio > 1), we use the BurstR adjustment
        from ITU-T G.107 Appendix I:
            Ie_eff = Ie + (95 - Ie) * (Ppl / burst_ratio) / (Ppl / burst_ratio + Bpl)

        This accounts for the fact that bursty loss with PLC (Packet Loss
        Concealment) can sometimes be less damaging per lost packet than
        isolated random losses, as PLC can interpolate short gaps.

        Args:
            profile: Codec impairment profile.
            loss_pct: Effective packet loss percentage.
            burst_ratio: Ratio of burst to random loss (>=1.0).

        Returns:
            Effective equipment impairment factor.
        """
        ie = profile.ie
        bpl = profile.bpl

        if loss_pct <= 0.0:
            return ie

        # Adjust for burst loss per G.107 Appendix I
        effective_loss = loss_pct / max(1.0, burst_ratio)

        # G.107 Equation: Ie_eff = Ie + (95 - Ie) * Ppl / (Ppl + Bpl)
        ie_eff = ie + (95.0 - ie) * effective_loss / (effective_loss + bpl)

        return ie_eff

    def _compute_effective_delay(
        self, base_delay_ms: float, jitter_ms: float, jitter_buffer_ms: float
    ) -> float:
        """Compute effective one-way delay including jitter buffer.

        The jitter buffer adds delay to compensate for packet arrival
        variation. The effective delay is:
            T_eff = T_network + T_codec + T_jitter_buffer

        For an adaptive jitter buffer, the actual buffer delay is
        approximately 2x the observed jitter (to absorb ~98% of variation).

        Args:
            base_delay_ms: Base network one-way delay in ms.
            jitter_ms: Measured jitter in ms.
            jitter_buffer_ms: Configured jitter buffer size in ms.

        Returns:
            Effective one-way delay in ms.
        """
        # Jitter buffer contribution: min of configured size or 2x jitter
        jb_delay = min(jitter_buffer_ms, max(jitter_ms * 2.0, 20.0))

        # Codec processing delay (typical packetization interval)
        codec_delay = 20.0  # ms, typical for 20ms frames

        return base_delay_ms + jb_delay + codec_delay

    def _compute_effective_loss(
        self, network_loss_pct: float, jitter_ms: float, jitter_buffer_ms: float
    ) -> float:
        """Compute effective packet loss including jitter buffer discards.

        Packets arriving too late for the jitter buffer playout schedule
        are discarded and counted as lost. The late-arrival discard rate
        depends on the jitter distribution relative to the buffer size.

        For a Gaussian jitter distribution:
            P_discard = erfc(jitter_buffer / (jitter * sqrt(2))) / 2

        Args:
            network_loss_pct: Network-level packet loss percentage.
            jitter_ms: Measured jitter (standard deviation of inter-arrival).
            jitter_buffer_ms: Jitter buffer size in ms.

        Returns:
            Effective loss percentage including discards.
        """
        if jitter_ms <= 0:
            return network_loss_pct

        # Late-arrival discard probability
        # Using complementary error function for Gaussian model
        ratio = jitter_buffer_ms / (jitter_ms * math.sqrt(2.0)) if jitter_ms > 0 else 10.0
        discard_pct = 100.0 * math.erfc(ratio) / 2.0

        # Total effective loss (independent events)
        # P_total = 1 - (1 - P_network)(1 - P_discard)
        p_net = network_loss_pct / 100.0
        p_disc = discard_pct / 100.0
        p_total = 1.0 - (1.0 - p_net) * (1.0 - p_disc)

        return p_total * 100.0

    @staticmethod
    def r_factor_to_mos(r_factor: float) -> float:
        """Convert R-factor to MOS using ITU-T G.107 formula.

        The mapping from R to MOS-LQE (Listening Quality Estimated) is:
            - R < 0:   MOS = 1.0
            - R > 100: MOS = 4.5
            - Otherwise:
              MOS = 1 + 0.035*R + R*(R-60)*(100-R)*7e-6

        This produces a scale from 1.0 (bad) to 4.5 (excellent).

        Args:
            r_factor: Transmission rating factor (0-100).

        Returns:
            MOS score (1.0-4.5).
        """
        if r_factor <= 0:
            return 1.0
        if r_factor >= 100:
            return 4.5

        mos = 1.0 + 0.035 * r_factor + r_factor * (r_factor - 60.0) * (100.0 - r_factor) * 7.0e-6
        return max(1.0, min(4.5, mos))

    @staticmethod
    def mos_to_r_factor(mos: float) -> float:
        """Approximate reverse mapping from MOS to R-factor.

        Since the G.107 MOS formula is a cubic, we use Newton's method
        to find the R-factor for a given MOS target.

        Args:
            mos: Target MOS score (1.0-4.5).

        Returns:
            Approximate R-factor (0-100).
        """
        if mos <= 1.0:
            return 0.0
        if mos >= 4.5:
            return 100.0

        # Newton-Raphson iteration
        r = 50.0  # initial guess
        for _ in range(20):
            # f(R) = 1 + 0.035*R + R*(R-60)*(100-R)*7e-6 - MOS
            f_r = 1.0 + 0.035 * r + r * (r - 60.0) * (100.0 - r) * 7.0e-6 - mos
            # f'(R) derivative
            f_prime = 0.035 + 7.0e-6 * ((r - 60.0) * (100.0 - r) + r * (100.0 - r) - r * (r - 60.0))
            if abs(f_prime) < 1e-12:
                break
            r_new = r - f_r / f_prime
            if abs(r_new - r) < 0.001:
                break
            r = r_new

        return max(0.0, min(100.0, r))

    def get_codec_profile(self, codec: CodecType | str) -> Optional[CodecProfile]:
        """Look up a codec impairment profile.

        Args:
            codec: Codec identifier.

        Returns:
            CodecProfile if found, None otherwise.
        """
        codec_key = codec if isinstance(codec, str) else codec.value
        profile = self.codec_profiles.get(codec_key)
        if profile is None:
            for key, prof in self.codec_profiles.items():
                check = key.value if hasattr(key, 'value') else key
                if check.lower() == codec_key.lower():
                    return prof
        return profile

    def list_codecs(self) -> list[dict[str, object]]:
        """List all configured codec profiles with their impairment values.

        Returns:
            List of codec profile dictionaries.
        """
        result = []
        for key, profile in self.codec_profiles.items():
            result.append({
                "codec": profile.name,
                "ie": profile.ie,
                "bpl": profile.bpl,
                "bitrate_kbps": profile.bitrate_kbps,
                "frame_size_ms": profile.frame_size_ms,
                "wideband": profile.wideband,
                "mos_at_0_loss": round(
                    self.calculate(codec=key, packet_loss_pct=0.0, one_way_delay_ms=50.0).mos,
                    2,
                ),
            })
        return result
