"""Unit tests for matching router-selected encoders to registered encoder URLs."""

import socket
import unittest
from unittest.mock import Mock, patch

from sglang.srt.disaggregation.encoder.routed_encoders import RoutedEncoderSelector
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")

_GETADDRINFO = "sglang.srt.disaggregation.encoder.routed_encoders.socket.getaddrinfo"


def _run_now(target):
    target()


def _addrinfo(*ips):
    return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, 0)) for ip in ips]


class TestRoutedEncoderSelector(CustomTestCase):
    def test_address_forms_name_the_registered_url(self):
        """A hint matches a registered URL whatever form names the same host
        and port, and the registered URL is returned as registered."""
        cases = [
            ("10.0.0.5:8000", "http://10.0.0.5:8000"),
            ("http://10.0.0.5:8000/", "http://10.0.0.5:8000"),
            (" 10.0.0.5:8000 ", "http://10.0.0.5:8000"),
            ("[fd00::5]:8000", "http://[fd00:0:0::5]:8000"),
            ("Encode-0.Encode:8000", "http://encode-0.encode:8000"),
            ("encode-0.encode:80", "http://encode-0.encode"),
            ("grpc://encode-0:50051", "grpc://encode-0:50051"),
        ]
        for hint, url in cases:
            with self.subTest(hint=hint):
                selector = RoutedEncoderSelector(run_in_background=_run_now)
                self.assertEqual(
                    selector.select(
                        hints=[hint], registered=["http://other:8000", url]
                    ),
                    [url],
                )

    def test_hints_never_add_an_encoder(self):
        """A hint that names no registered host and port selects nothing, so a
        request header cannot send media to an address of its choosing."""
        registered = ["http://10.0.0.5:8000", "http://encode-0.encode:8000"]
        for hint in (
            "10.0.0.6:8000",
            "10.0.0.5:8001",
            "evil.example:8000",
            "encode-0.encode.other:8000",
            "10.0.0.5",
            "[fd00::5]",
            "http://",
            "a:b:c",
            "",
        ):
            with self.subTest(hint=hint), patch(_GETADDRINFO, return_value=[]):
                selector = RoutedEncoderSelector(run_in_background=_run_now)
                self.assertEqual(
                    selector.select(hints=[hint], registered=registered), []
                )

    def test_selection_keeps_hint_order_without_repeats(self):
        selector = RoutedEncoderSelector(run_in_background=_run_now)
        a, b = "http://10.0.0.5:8000", "http://10.0.0.6:8000"
        self.assertEqual(
            selector.select(
                hints=["10.0.0.6:8000", "10.0.0.5:8000", "http://10.0.0.6:8000"],
                registered=[a, b],
            ),
            [b, a],
        )

    def test_an_ip_hint_matches_a_host_name_once_resolved(self):
        """Resolution runs off the request path: the request whose IP hint
        starts it matches nothing, and later requests match the host name."""
        url = "http://encode-cpu-0.encode:8000"
        selector = RoutedEncoderSelector(run_in_background=_run_now)
        with patch(_GETADDRINFO, return_value=_addrinfo("10.0.0.7")) as resolve:
            first = selector.select(hints=["10.0.0.7:8000"], registered=[url])
            second = selector.select(hints=["10.0.0.7:8000"], registered=[url])
            other_port = selector.select(hints=["10.0.0.7:9000"], registered=[url])
        self.assertEqual(first, [])
        self.assertEqual(second, [url])
        self.assertEqual(other_port, [])
        resolve.assert_called_once()

    def test_resolving_registered_names_lets_the_first_ip_hint_match(self):
        """A language worker resolves its encoder host names before the first
        routed request, so that request matches; registered IPs need no
        resolution."""
        registered = ["http://encode-cpu-0.encode:8000", "http://10.0.0.9:8000"]
        selector = RoutedEncoderSelector(run_in_background=_run_now)
        with patch(_GETADDRINFO, return_value=_addrinfo("10.0.0.7")) as resolve:
            selector.resolve_in_background(registered)
            first = selector.select(hints=["10.0.0.7:8000"], registered=registered)
        self.assertEqual(first, ["http://encode-cpu-0.encode:8000"])
        self.assertEqual(
            [call.args[0] for call in resolve.call_args_list], ["encode-cpu-0.encode"]
        )

    def test_registered_ips_start_no_resolution(self):
        run_in_background = Mock()
        selector = RoutedEncoderSelector(run_in_background=run_in_background)
        selector.resolve_in_background(["http://10.0.0.9:8000", "[fd00::5]:8000"])
        run_in_background.assert_not_called()

    def test_a_changed_address_is_resolved_again_after_the_interval(self):
        """A restarted encoder gets a new IP under the same name. Misses
        re-resolve at most once per interval, never once per request."""
        url = "http://encode-cpu-0.encode:8000"
        clock = [100.0]
        selector = RoutedEncoderSelector(
            resolve_interval_s=10.0, run_in_background=_run_now
        )
        with (
            patch(
                "sglang.srt.disaggregation.encoder.routed_encoders.time.monotonic",
                side_effect=lambda: clock[0],
            ),
            patch(_GETADDRINFO, return_value=_addrinfo("10.0.0.7")) as resolve,
        ):
            selector.select(hints=["10.0.0.7:8000"], registered=[url])
            resolve.return_value = _addrinfo("10.0.0.8")
            clock[0] = 105.0
            self.assertEqual(
                selector.select(hints=["10.0.0.8:8000"], registered=[url]), []
            )
            self.assertEqual(resolve.call_count, 1)
            clock[0] = 110.0
            selector.select(hints=["10.0.0.8:8000"], registered=[url])
            self.assertEqual(
                selector.select(hints=["10.0.0.8:8000"], registered=[url]), [url]
            )
        self.assertEqual(resolve.call_count, 2)

    def test_a_failed_resolution_keeps_the_last_addresses(self):
        url = "http://encode-cpu-0.encode:8000"
        selector = RoutedEncoderSelector(
            resolve_interval_s=0.0, run_in_background=_run_now
        )
        with patch(_GETADDRINFO, return_value=_addrinfo("10.0.0.7")) as resolve:
            selector.select(hints=["10.0.0.7:8000"], registered=[url])
            resolve.side_effect = socket.gaierror("temporary failure")
            selector.select(hints=["10.0.0.9:8000"], registered=[url])
            self.assertEqual(resolve.call_count, 2)
            self.assertEqual(
                selector.select(hints=["10.0.0.7:8000"], registered=[url]), [url]
            )


if __name__ == "__main__":
    unittest.main()
