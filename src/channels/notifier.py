"""Multi-channel communication layer (email, sms, push).

In production this connects to ESP/SMS gateway/push providers; in the prototype
sent messages are appended to an in-memory log. ``send_detailed`` exposes a
per-channel delivery contract (sent count, skipped channels, partial success).
"""

from __future__ import annotations

from dataclasses import dataclass, field

VALID_CHANNELS = ("email", "sms", "push")


@dataclass
class MessageRecord:
    customer_id: str
    channel: str
    content: str

    def to_dict(self) -> dict:
        return self.__dict__


@dataclass
class DeliveryReport:
    customer_id: str
    requested_channels: list[str] = field(default_factory=list)
    records: list[MessageRecord] = field(default_factory=list)
    per_channel: dict[str, int] = field(default_factory=dict)
    skipped_channels: list[str] = field(default_factory=list)

    @property
    def sent(self) -> int:
        return len(self.records)

    @property
    def partial_success(self) -> bool:
        return 0 < self.sent < len(self.requested_channels)

    def to_dict(self) -> dict:
        return {
            "customer_id": self.customer_id,
            "requested_channels": self.requested_channels,
            "sent": self.sent,
            "per_channel": self.per_channel,
            "skipped_channels": self.skipped_channels,
            "partial_success": self.partial_success,
            "records": [record.to_dict() for record in self.records],
        }


class ChannelNotifier:
    """Send a message to a customer over multiple channels."""

    def __init__(self, enabled_channels: list[str] | None = None) -> None:
        self.enabled_channels = enabled_channels or ["email", "sms", "push"]
        self.sent: list[MessageRecord] = []

    def send_detailed(
        self,
        customer_id: str,
        message: str,
        channels: list[str] | None = None,
    ) -> DeliveryReport:
        targets = list(channels or self.enabled_channels)
        report = DeliveryReport(
            customer_id=customer_id,
            requested_channels=targets,
            per_channel={channel: 0 for channel in targets},
        )
        for channel in targets:
            if channel not in VALID_CHANNELS or channel not in self.enabled_channels:
                if channel not in report.skipped_channels:
                    report.skipped_channels.append(channel)
                continue
            record = MessageRecord(customer_id=customer_id, channel=channel, content=message)
            self.sent.append(record)
            report.records.append(record)
            report.per_channel[channel] = report.per_channel.get(channel, 0) + 1
        return report

    def send(
        self,
        customer_id: str,
        message: str,
        channels: list[str] | None = None,
    ) -> list[MessageRecord]:
        return self.send_detailed(customer_id, message, channels=channels).records
