"""Regression tests for commercial hardening, security, and locale support."""

from __future__ import annotations

import asyncio
from datetime import datetime
from pathlib import Path
from threading import RLock
import unittest
from unittest.mock import MagicMock, patch

from analytics.fall_detection import FallDetector
from analytics.intrusion import IntrusionDetector
from analytics.zone import Zone
from core.tracker import TrackedObject
from notifications.discord_bot import DiscordBot
from notifications.siren import SirenController
from notifications.telegram_bot import TelegramBot


def _person(
    track_id: int = 1,
    pose_label: str = "standing_still",
    bbox: tuple[float, float, float, float] = (20.0, 20.0, 80.0, 120.0),
) -> TrackedObject:
    cx = (bbox[0] + bbox[2]) / 2.0
    cy = (bbox[1] + bbox[3]) / 2.0
    return TrackedObject(
        track_id=track_id,
        bbox_xyxy=bbox,
        class_id=0,
        class_name="person",
        confidence=0.9,
        center_history=[(cx, cy)],
        identity_label="Stranger",
        identity_kind="stranger",
        pose_label=pose_label,
    )


class CommercialHardeningTests(unittest.TestCase):
    def test_intrusion_zone_alerts_when_enabled_and_skips_auto_global_zone(self) -> None:
        detector = IntrusionDetector(reset_frames=2, zone_alerts_enabled=True)
        auto_zone = Zone(
            id="__global_intrusion__",
            name="Full Frame",
            zone_type="intrusion",
            polygon=[(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)],
            auto_generated=True,
        )
        restricted = Zone(
            id="vault",
            name="Vault",
            zone_type="intrusion",
            polygon=[(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)],
            auto_generated=False,
        )
        alerts = detector.analyze(
            "cam",
            "Camera",
            [_person(1)],
            [auto_zone, restricted],
            [],
            (100, 100, 3),
            datetime(2026, 12, 10, 12, 0, 0),
        )

        self.assertEqual(1, len(alerts))
        self.assertEqual("intrusion", alerts[0]["type"])
        self.assertEqual("vault", alerts[0]["zone_id"])

    def test_fall_detector_emits_english_alerts_in_en_locale(self) -> None:
        detector = FallDetector(
            {
                "locale": "en",
                "fall_detection": {
                    "min_upright_seconds": 1,
                    "max_transition_seconds": 3,
                    "min_vertical_drop_ratio": 0.2,
                    "lying_alert_seconds": 10,
                    "emergency_number": "911",
                },
            }
        )
        ts = datetime(2026, 12, 10, 12, 0, 0)
        upright = _person(1, pose_label="standing_still", bbox=(20.0, 20.0, 80.0, 120.0))
        lying = _person(1, pose_label="lying", bbox=(10.0, 70.0, 110.0, 130.0))

        with patch("analytics.fall_detection.time.monotonic", return_value=0.0):
            detector.analyze("cam", "Camera", [upright], ts)
        with patch("analytics.fall_detection.time.monotonic", return_value=1.0):
            detector.analyze("cam", "Camera", [upright], ts)
        with patch("analytics.fall_detection.time.monotonic", return_value=1.2):
            detector.analyze("cam", "Camera", [lying], ts)
        with patch("analytics.fall_detection.time.monotonic", return_value=11.5):
            alerts = detector.analyze("cam", "Camera", [lying], ts)

        self.assertEqual(1, len(alerts))
        self.assertEqual("POSSIBLE FALL DETECTED", alerts[0]["title"])
        self.assertIn("911", alerts[0]["recommended_action"])
        self.assertNotIn("NGƯỜI", alerts[0]["title"])

    def test_telegram_and_discord_use_english_action_label_by_default(self) -> None:
        alert = {
            "type": "possible_fall",
            "title": "POSSIBLE FALL DETECTED",
            "camera_name": "Lobby",
            "class_name": "person",
            "track_id": 1,
            "recommended_action": "Check live view.",
        }
        tg_caption = TelegramBot({"locale": "en"})._build_caption(alert)
        dc_message = DiscordBot({"locale": "en"})._build_message(alert)

        self.assertIn("Action:", tg_caption)
        self.assertNotIn("Hành động", tg_caption)
        self.assertIn("**Action:**", dc_message)
        self.assertNotIn("Hành động", dc_message)

    def test_siren_command_mode_requires_explicit_env_opt_in(self) -> None:
        siren = SirenController(
            {"siren": {"enabled": True, "mode": "command", "command": "echo test"}}
        )
        with patch.dict("os.environ", {"SCT_CAMERA_ALLOW_SIREN_COMMAND": "0"}):
            triggered = asyncio.run(siren.trigger({"type": "intrusion"}))

        self.assertFalse(triggered)

    def test_settings_template_does_not_leak_secrets_in_value_attributes(self) -> None:
        root = Path(__file__).parents[1]
        settings_html = (root / "web" / "templates" / "settings.html").read_text(
            encoding="utf-8"
        )
        base_html = (root / "web" / "templates" / "base.html").read_text(encoding="utf-8")

        self.assertNotIn('value="{{ settings.telegram.bot_token }}"', settings_html)
        self.assertNotIn("value=\"{{ settings.discord.webhook_url", settings_html)
        self.assertIn('<html lang="en">', base_html)

    def test_upsert_camera_respects_auto_apply_profile_flag(self) -> None:
        from web.app import RuntimeState

        runtime = RuntimeState.__new__(RuntimeState)
        runtime._lock = RLock()
        runtime.settings = {
            "pipeline": {
                "stream_max_height": 720,
                "auto_apply_max_quality_profile": False,
            },
            "behavior": {},
        }
        runtime.cameras = {}
        runtime.frame_buffers = {}
        runtime.pipelines = {}
        runtime.behavior_engine = MagicMock()
        runtime.behavior_engine.get_counters.return_value = {}
        runtime.update_settings = MagicMock(return_value={})
        runtime._save_camera_config = MagicMock()
        runtime._restart_pipeline = MagicMock()

        runtime.upsert_camera(
            {"name": "Entrance", "source": "rtsp://cam/stream", "enabled": True}
        )

        runtime.update_settings.assert_not_called()

    def test_settings_api_rejects_sensitive_sections_and_siren_command(self) -> None:
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from web.routes import config_api

        class _Runtime:
            def update_settings(self, payload: dict) -> dict:
                return {
                    "web": {"auth": {"password": "secret"}},
                    "telegram": {"bot_token": "tok-123"},
                    "discord": {"webhook_url": "https://discord.com/api/webhooks/1/abc"},
                    **payload,
                }

        app = FastAPI()
        app.state.runtime = _Runtime()
        app.include_router(config_api.router)
        client = TestClient(app)

        self.assertEqual(
            422,
            client.put("/api/settings", json={"web": {"auth": {"enabled": False}}}).status_code,
        )
        self.assertEqual(
            422,
            client.put("/api/settings", json={"database": {"path": "x.db"}}).status_code,
        )
        self.assertEqual(
            422,
            client.put(
                "/api/settings",
                json={"siren": {"enabled": True, "mode": "command", "command": "calc"}},
            ).status_code,
        )
        ok = client.put("/api/settings", json={"locale": "en", "siren": {"enabled": True}})
        self.assertEqual(200, ok.status_code)
        self.assertNotIn("web", ok.json())
        self.assertEqual("***", ok.json()["telegram"]["bot_token"])
        self.assertEqual("***", ok.json()["discord"]["webhook_url"])


if __name__ == "__main__":
    unittest.main()
