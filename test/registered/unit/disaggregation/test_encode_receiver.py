"""Unit tests for the encode-disaggregation receiver."""

import asyncio
import time
import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import torch

from sglang.srt.disaggregation.encoder.receiver import (
    EmbeddingData,
    MMReceiverHTTP,
    MultiModalEmbeddingData,
    WaitingMMRequestStatus,
    WaitingRDMARequest,
)
from sglang.srt.disaggregation.encoder.routed_encoders import RoutedEncoderSelector
from sglang.srt.environ import envs
from sglang.srt.managers.io_struct import (
    AbortReq,
    GenerateReqInput,
    TokenizedGenerateReqInput,
)
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.multimodal.modality import Modality
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestWaitingRequestTimeout(CustomTestCase):
    def test_a_result_reached_in_the_timeout_tick_is_kept(self):
        receiver = MMReceiverHTTP.__new__(MMReceiverHTTP)
        receiver.recv_timeout = 0.0
        receiver.waiting_by_rid = {}
        receiver.tp_group = SimpleNamespace(cpu_group=None)
        receiver._drain_scheduler_embeddings = Mock()
        receiver.create_req = Mock()
        waiting_req = SimpleNamespace(
            rid="r",
            recv_req=SimpleNamespace(rid="r"),
            start_time=0.0,
            status=WaitingMMRequestStatus.PENDING,
            release_resources=Mock(),
            close_recv_socket=Mock(),
        )

        def recv():
            waiting_req.status = WaitingMMRequestStatus.SUCCESS

        waiting_req._try_recv_mm_data = recv
        receiver.waiting_list = [waiting_req]

        with patch("torch.distributed.all_reduce"):
            new_recv_reqs, abort_reqs = receiver._process_waiting_requests([], None)

        self.assertEqual(new_recv_reqs, [waiting_req.recv_req])
        self.assertEqual(abort_reqs, [])
        waiting_req.release_resources.assert_not_called()

    def test_an_abort_in_the_completion_tick_stops_the_waiting_request(self):
        """An AbortReq arriving in the tick its waiting request receives its
        embeddings must abort the request instead of letting it trail the
        AbortReq in new_recv_reqs and enter the scheduler."""
        receiver = _abort_test_receiver()
        waiting_req = _completing_waiting_req(SimpleNamespace(rid="r"))
        receiver.waiting_list = [waiting_req]
        receiver.waiting_by_rid = {"r": waiting_req}
        abort = AbortReq(rid="r")

        with patch("torch.distributed.all_reduce"):
            new_recv_reqs, abort_reqs = receiver._process_waiting_requests(
                [abort], None
            )

        self.assertEqual(new_recv_reqs, [abort])
        self.assertEqual(abort_reqs, [(waiting_req.recv_req, "Aborted by user", 400)])
        self.assertEqual(receiver.waiting_list, [])
        self.assertEqual(receiver.waiting_by_rid, {})

    def test_an_abort_batched_after_its_request_stops_the_request(self):
        """A request and its AbortReq read in one batch: the request starts
        waiting, then the AbortReq after it must abort it before it receives its
        embeddings in the same tick and trails the AbortReq into the scheduler."""
        receiver = _abort_test_receiver()
        receiver.waiting_list = []
        receiver.waiting_by_rid = {}
        receiver.mm_processor = None
        receiver.model_type = None
        receiver.hostname = "localhost"
        receiver.scheduler_recv_socket = None
        receiver.scheduler_context = None
        receiver.scheduler_embedding_port = 0
        recv_req = Mock(
            spec=TokenizedGenerateReqInput,
            rid="r",
            need_wait_for_mm_inputs=True,
            encoder_urls=["http://encoder"],
        )
        started = []

        def waiting_cls(*, rid, recv_req, **kwargs):
            waiting_req = _completing_waiting_req(recv_req)
            waiting_req.send_encode_request = Mock()
            started.append(waiting_req)
            return waiting_req

        abort = AbortReq(rid="r")

        with patch("torch.distributed.all_reduce"):
            new_recv_reqs, abort_reqs = receiver._process_waiting_requests(
                [recv_req, abort], waiting_cls
            )

        self.assertEqual(len(started), 1)
        self.assertEqual(new_recv_reqs, [abort])
        self.assertEqual(abort_reqs, [(recv_req, "Aborted by user", 400)])
        self.assertEqual(receiver.waiting_list, [])
        self.assertEqual(receiver.waiting_by_rid, {})

    def test_an_abort_applies_only_to_requests_received_before_it(self):
        """With [abort_all, new_request] in one poll, the new request must keep
        waiting for its embeddings; the forwarded AbortReq reaching the
        scheduler must not abort it a second time."""
        receiver = _abort_test_receiver()
        receiver.waiting_list = []
        receiver.waiting_by_rid = {}
        receiver.mm_processor = None
        receiver.model_type = None
        receiver.hostname = "localhost"
        receiver.scheduler_recv_socket = None
        receiver.scheduler_context = None
        receiver.scheduler_embedding_port = 0
        recv_req = Mock(
            spec=TokenizedGenerateReqInput,
            rid="new",
            need_wait_for_mm_inputs=True,
            encoder_urls=["http://encoder"],
        )

        def waiting_cls(*, rid, recv_req, **kwargs):
            waiting_req = _completing_waiting_req(recv_req)
            waiting_req.start_time = time.time()
            waiting_req._try_recv_mm_data = lambda: None
            waiting_req.send_encode_request = Mock()
            return waiting_req

        abort = AbortReq(abort_all=True)

        with patch("torch.distributed.all_reduce"):
            new_recv_reqs, abort_reqs = receiver._process_waiting_requests(
                [abort, recv_req], waiting_cls
            )
        scheduler = SimpleNamespace(
            mm_receiver=receiver,
            request_lists=lambda: {},
            collect_inflight_reqs=lambda: [],
        )
        for req in new_recv_reqs:
            Scheduler.abort_request(scheduler, req)

        self.assertEqual(new_recv_reqs, [abort])
        self.assertEqual(abort_reqs, [])
        self.assertEqual(len(receiver.waiting_list), 1)
        self.assertEqual(
            receiver.waiting_list[0].status, WaitingMMRequestStatus.PENDING
        )


def _abort_test_receiver():
    receiver = MMReceiverHTTP.__new__(MMReceiverHTTP)
    receiver.recv_timeout = 10.0
    receiver.tp_size = 1
    receiver.tp_group = SimpleNamespace(cpu_group=None)
    receiver._drain_scheduler_embeddings = Mock()
    receiver.create_req = lambda recv_req: recv_req
    return receiver


def _completing_waiting_req(recv_req):
    """A waiting request that receives its embeddings on its first receive
    attempt unless it was failed first."""
    waiting_req = SimpleNamespace(
        rid=recv_req.rid,
        recv_req=recv_req,
        start_time=0.0,
        status=WaitingMMRequestStatus.PENDING,
        error_msg=None,
        error_code=None,
        release_resources=Mock(),
        close_recv_socket=Mock(),
    )

    def fail_and_release(error_msg, error_code=None):
        waiting_req.error_msg = error_msg
        waiting_req.error_code = error_code
        waiting_req.status = WaitingMMRequestStatus.FAIL
        waiting_req.release_resources()
        waiting_req.close_recv_socket()

    def recv():
        if waiting_req.status == WaitingMMRequestStatus.PENDING:
            waiting_req.status = WaitingMMRequestStatus.SUCCESS

    waiting_req._fail_and_release = fail_and_release
    waiting_req._try_recv_mm_data = recv
    return waiting_req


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


def _construct_tokenizer_side_receiver():
    """Build an MMReceiverHTTP through its constructor, as the tokenizer process
    does, and return it with the mock that replaces
    RoutedEncoderSelector.resolve_in_background."""
    module = "sglang.srt.disaggregation.encoder.receiver"
    runtime_context = {
        "get_disagg": SimpleNamespace(
            encoder_transfer_backend="zmq_to_tokenizer", encoder_urls=list(_ENCODERS)
        ),
        "get_serving": SimpleNamespace(host="127.0.0.1"),
        "get_parallel": SimpleNamespace(tp_rank=0, tp_size=1, tp_group=None),
        "get_device": SimpleNamespace(device="cpu", gpu_id=0),
        "get_local_ip_auto": "127.0.0.1",
    }
    with ExitStack() as stack:
        for name, value in runtime_context.items():
            stack.enter_context(patch(f"{module}.{name}", return_value=value))
        stack.enter_context(patch(f"{module}.zmq"))
        resolve = stack.enter_context(
            patch.object(RoutedEncoderSelector, "resolve_in_background")
        )
        receiver = MMReceiverHTTP(server_args=Mock())
    return receiver, resolve


class TestRoutedEncoderStartupResolution(CustomTestCase):
    def test_a_routing_header_resolves_the_encoder_urls_at_startup(self):
        with envs.SGLANG_ENCODER_ROUTING_HEADER.override("x-llm-d-encoder-hosts-ports"):
            receiver, resolve = _construct_tokenizer_side_receiver()
        self.assertEqual(receiver.encode_urls, _ENCODERS)
        resolve.assert_called_once_with(receiver.encode_urls)

    def test_without_a_routing_header_nothing_is_resolved_at_startup(self):
        with envs.SGLANG_ENCODER_ROUTING_HEADER.override(None):
            _, resolve = _construct_tokenizer_side_receiver()
        resolve.assert_not_called()


class TestRDMAViewDtype(CustomTestCase):
    def test_view_uses_the_encoder_dtype_over_the_model_dtype(self):
        part = EmbeddingData(
            req_id="rid",
            num_parts=1,
            part_idx=0,
            grid_dim=torch.tensor([[1, 2, 2]]),
            modality=Modality.IMAGE,
            embedding_shape=[4, 8],
            dtype=torch.bfloat16,
        )
        request = WaitingRDMARequest.__new__(WaitingRDMARequest)
        request.dtype = torch.float16
        request.recv_embedding_data = MultiModalEmbeddingData.from_embedding_data(part)

        self.assertEqual(request._view_dtype(), torch.bfloat16)


if __name__ == "__main__":
    unittest.main()
