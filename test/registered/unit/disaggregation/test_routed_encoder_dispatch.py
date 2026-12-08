"""Unit tests for dispatching a request to the encoders its router selected."""

import asyncio
import unittest
from unittest.mock import AsyncMock, Mock, patch

from sglang.srt.disaggregation.encoder.receiver import MMReceiverHTTP
from sglang.srt.disaggregation.encoder.routed_encoders import RoutedEncoderSelector
from sglang.srt.managers.io_struct import GenerateReqInput
from sglang.srt.multimodal.modality import Modality
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


_ENCODERS = [
    "http://10.0.0.1:8000",
    "http://10.0.0.2:8000",
    "http://10.0.0.3:8000",
]


def _dispatch_test_receiver():
    receiver = MMReceiverHTTP.__new__(MMReceiverHTTP)
    receiver.encode_urls = list(_ENCODERS)
    receiver.routed_encoder_selector = RoutedEncoderSelector(
        run_in_background=lambda target: target()
    )
    return receiver


def _eight_image_request(routed_encoder_urls):
    return GenerateReqInput(
        text="describe",
        image_data=[f"img{i}.jpg" for i in range(8)],
        rid="r",
        routed_encoder_urls=routed_encoder_urls,
    )


class TestRoutedEncoderDispatch(CustomTestCase):
    def _send(self, obj):
        receiver = _dispatch_test_receiver()
        with patch("sglang.srt.disaggregation.encoder.receiver.threading.Thread"):
            receiver.send_encode_request(obj)

    def test_a_routed_request_goes_whole_to_the_named_encoder(self):
        """The scheduler registers its receive address with the encoders of
        obj.encoder_urls that num_items_assigned gives items, so a routed
        request must freeze only the named encoder with every item on it."""
        obj = _eight_image_request(["10.0.0.3:8000"])
        self._send(obj)
        self.assertTrue(obj.need_wait_for_mm_inputs)
        self.assertEqual(obj.encoder_urls, ["http://10.0.0.3:8000"])
        self.assertEqual(obj.num_items_assigned, {Modality.IMAGE: [8]})

    def test_hints_that_name_no_encoder_keep_the_split(self):
        for routed_encoder_urls in (None, [], ["10.0.0.9:8000"]):
            with self.subTest(routed_encoder_urls=routed_encoder_urls):
                obj = _eight_image_request(routed_encoder_urls)
                self._send(obj)
                self.assertEqual(obj.encoder_urls, _ENCODERS)
                assigned = obj.num_items_assigned[Modality.IMAGE]
                self.assertEqual(sorted(assigned), [2, 3, 3])

    def test_zmq_to_tokenizer_dispatches_to_the_named_encoder(self):
        receiver = _dispatch_test_receiver()
        receiver.context = None
        receiver.host = "127.0.0.1"
        receiver.recv_timeout = 5.0
        receiver.encode = AsyncMock(return_value=None)
        receiver._recv_mm_data = AsyncMock(return_value="embeddings")
        obj = _eight_image_request(["http://10.0.0.2:8000"])
        with patch(
            "sglang.srt.disaggregation.encoder.receiver.get_zmq_socket_on_host",
            return_value=(5555, Mock()),
        ):
            result = asyncio.run(
                receiver.recv_mm_data(obj, mm_processor=None, prompt="describe")
            )
        self.assertEqual(result, "embeddings")
        self.assertEqual(
            receiver.encode.call_args.kwargs["encode_urls"], ["http://10.0.0.2:8000"]
        )


if __name__ == "__main__":
    unittest.main()
