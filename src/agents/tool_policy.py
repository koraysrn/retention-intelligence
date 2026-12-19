"""Role and approval policy for agent tools."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ToolPolicy:
    name: str
    required_roles: frozenset[str]
    approval_level: str
    risk_level: str


TOOL_POLICIES: dict[str, ToolPolicy] = {
    "list_risk_segments": ToolPolicy(
        name="list_risk_segments",
        required_roles=frozenset({"admin", "read"}),
        approval_level="none",
        risk_level="low",
    ),
    "send_coupon_to_risk_segment": ToolPolicy(
        name="send_coupon_to_risk_segment",
        required_roles=frozenset({"admin"}),
        approval_level="human_confirmation",
        risk_level="high",
    ),
}


def get_tool_policy(tool_name: str) -> ToolPolicy:
    if tool_name not in TOOL_POLICIES:
        raise ValueError(f"Unknown tool: {tool_name}")
    return TOOL_POLICIES[tool_name]


def evaluate_tool_access(tool_name: str, role: str, confirm: bool = False) -> dict:
    """Evaluate role and approval-level access for a tool invocation."""
    policy = get_tool_policy(tool_name)
    normalized_role = str(role or "").strip().lower()
    if normalized_role not in policy.required_roles:
        return {
            "allowed": False,
            "blocked_reason": "forbidden_role",
            "required_roles": sorted(policy.required_roles),
            "approval_level": policy.approval_level,
            "risk_level": policy.risk_level,
        }
    needs_confirmation = policy.approval_level != "none"
    return {
        "allowed": True,
        "blocked_reason": None,
        "required_roles": sorted(policy.required_roles),
        "approval_level": policy.approval_level,
        "risk_level": policy.risk_level,
        "requires_confirmation": bool(needs_confirmation and not confirm),
    }
