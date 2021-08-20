# VoIP Quality Monitor

[![Build Status](https://img.shields.io/github/actions/workflow/status/kambidi1973/voip-quality-monitor/ci.yml?branch=main)](https://github.com/kambidi1973/voip-quality-monitor/actions)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://python.org)
[![Docker](https://img.shields.io/badge/Docker-Ready-blue.svg)](Dockerfile)

A real-time **VoIP call quality monitoring and analytics platform** that captures RTP/RTCP streams, computes MOS (Mean Opinion Score) using the ITU-T G.107 E-model, detects quality degradation patterns, and provides actionable insights for network operations teams.

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                   VoIP Quality Monitor                       │
│                                                             │
│  ┌──────────┐  ┌──────────────┐  ┌───────────────────────┐ │
│  │  Packet   │  │  RTP/RTCP    │  │  Quality Analytics    │ │
│  │  Capture  │──│  Analyzer    │──│  Engine               │ │
│  │  Engine   │  │              │  │  ┌─────────────────┐  │ │
│  └──────────┘  └──────────────┘  │  │ MOS Calculator  │  │ │
│                                   │  │ (ITU-T G.107)   │  │ │
│  ┌──────────┐  ┌──────────────┐  │  ├─────────────────┤  │ │
│  │  SIP      │  │  RTCP        │  │  │ Jitter Analyzer │  │ │
│  │  Tracker  │──│  Statistics  │──│  ├─────────────────┤  │ │
│  │          │  │  Collector   │  │  │ QoS Analyzer    │  │ │
│  └──────────┘  └──────────────┘  │  └─────────────────┘  │ │
│                                   └───────────┬───────────┘ │
│  ┌──────────────────────────────────────────────────────┐   │
│  │              REST API & Dashboard                     │   │
│  └──────────────────────────────────────────────────────┘   │
└─────────────┬────────────────┬─────────────────┬────────────┘
         ┌────▼────┐      ┌────▼────┐       ┌────▼────┐
         │InfluxDB │      │  Prom.  │       │ Grafana │
         │ Storage │      │ Export  │       │  Dash   │
         └─────────┘      └─────────┘       └─────────┘
```

## Features

### Core Quality Metrics
- **MOS Estimation** — ITU-T G.107 E-model implementation with R-factor calculation, accounting for codec impairments, delay, jitter, and packet loss
- **Jitter Analysis** — RFC 3550 interarrival jitter computation with burst/gap detection and jitter buffer performance estimation
- **Packet Loss Detection** — Sequential and burst loss pattern detection with concealment effectiveness analysis
- **RTCP Analysis** — Full SR/RR parsing with round-trip time, fraction lost, and cumulative statistics

### SIP Integration
- **Call Tracking** — Correlate RTP streams with SIP dialogs via INVITE/SDP inspection
- **Codec Detection** — Automatic codec identification from SDP negotiation (G.711, G.729, Opus, AMR-WB)
- **Call Flow Correlation** — Map quality metrics to specific call sessions

### Monitoring & Alerting
- **Real-time Dashboard** — WebSocket-based live quality feed
- **Threshold Alerting** — Configurable alerts for MOS degradation, high jitter, excessive packet loss
- **Prometheus Export** — Native Prometheus metrics endpoint for integration with existing monitoring stacks
- **Historical Trending** — InfluxDB storage for long-term quality trend analysis

### Reporting
- **Call Detail Records** — Quality-enriched CDRs with per-call MOS, jitter, and loss statistics
- **Network Health Reports** — Aggregate quality metrics per trunk, region, or codec
- **SLA Compliance** — Automated SLA violation detection and reporting

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Language | Python 3.10+ |
| Web Framework | FastAPI |
| Packet Capture | scapy / pyshark |
| Time-series DB | InfluxDB |
| Metrics | Prometheus client |
| Dashboard | Grafana |
| Message Queue | Redis Pub/Sub |
| Containerization | Docker / Docker Compose |

## Quick Start

```bash
# Clone the repository
git clone https://github.com/kambidi1973/voip-quality-monitor.git
cd voip-quality-monitor

# Start with Docker Compose (includes InfluxDB, Prometheus, Grafana)
docker-compose up -d

# Or run locally
pip install -r requirements.txt
python -m src.main --config config/default.yaml

# Access the dashboard
open http://localhost:3000  # Grafana (admin/admin)
open http://localhost:8080/docs  # API documentation
```

## Configuration

```yaml
# config/default.yaml
capture:
  interface: "eth0"
  bpf_filter: "udp portrange 10000-20000"
  buffer_size: 65536

quality:
  mos:
    codec_defaults:
      G.711: {ie: 0, bpl: 25.1}
      G.729: {ie: 11, bpl: 19.0}
      Opus:  {ie: 3, bpl: 20.0}
  thresholds:
    mos_warning: 3.5
    mos_critical: 3.0
    jitter_warning_ms: 30
    jitter_critical_ms: 50
    loss_warning_pct: 1.0
    loss_critical_pct: 3.0

alerts:
  enabled: true
  webhook_url: "https://hooks.slack.com/services/..."
  email:
    smtp_host: "smtp.example.com"
    recipients: ["noc@example.com"]

storage:
  influxdb:
    url: "http://localhost:8086"
    database: "voip_quality"
    retention: "90d"
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/v1/calls` | List active monitored calls |
| GET | `/api/v1/calls/{id}/quality` | Get quality metrics for a call |
| GET | `/api/v1/metrics/summary` | Aggregate quality summary |
| GET | `/api/v1/metrics/mos/history` | MOS score time series |
| GET | `/api/v1/alerts` | List active quality alerts |
| POST | `/api/v1/capture/start` | Start packet capture |
| POST | `/api/v1/capture/stop` | Stop packet capture |
| GET | `/metrics` | Prometheus metrics endpoint |

## MOS Calculation (ITU-T G.107)

The E-model computes an R-factor (0-100) that maps to MOS (1.0-4.5):

```
R = R0 - Is - Id - Ie_eff + A

Where:
  R0 = 93.2  (base signal-to-noise ratio)
  Is = simultaneous impairment factor
  Id = delay impairment factor  
  Ie_eff = equipment impairment factor (codec + packet loss)
  A = advantage factor

MOS = 1 + 0.035*R + R*(R-60)*(100-R)*7e-6  (for 0 < R < 100)
```

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/improvement`)
3. Commit your changes
4. Push and open a Pull Request

## License

Apache License 2.0 — see [LICENSE](LICENSE) for details.

## Author

**Gopala Rao Kambidi** — Senior Technology Architect specializing in VoIP quality engineering and telecom network monitoring.
